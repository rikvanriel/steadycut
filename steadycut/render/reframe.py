"""Render a reframed flat video from a camera path.

The path is a sparse list of control points -- time, yaw, pitch, roll, fov.
`sendcmd` drives `v360`'s runtime parameters, and the path is resampled to one
absolute command per frame before being written out.

Expressions are deliberately not used.  `lerp(from, to, TI)` does not deliver
the intended value: with TI as interval seconds it overshoots, and normalising
by the interval length still disagreed with the equivalent constant orientation
by 35.5 deg at the midpoint of a 0->10 deg ramp.  Absolute commands are
delivered faithfully, so resolution comes from resampling rather than from
interpolation inside the filter.

Two details are easy to get wrong.  The commands must come from a file: passing
them inline through -vf means the shell mangles the quoting.  And `sendcmd` has
to sit before `v360` in the chain, since it forwards commands to the filter that
follows it.
"""

from __future__ import annotations

import math
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

FPS = 29.97

_FPS_CACHE: dict = {}

_FFPROBE_TIMEOUT = 30.0


def source_fps(source, timeout: float = _FFPROBE_TIMEOUT) -> float:
    """Exact frame rate of the source, cached.

    Probed rather than assumed: 30000/1001 is not 29.97, and at these clip
    lengths the difference is small but the frame grid it defines is what the
    seek has to land on.
    """
    key = str(source)
    if key not in _FPS_CACHE:
        try:
            out = subprocess.run(
                ["ffprobe", "-v", "error", "-select_streams", "v:0",
                 "-show_entries", "stream=r_frame_rate",
                 "-of", "default=noprint_wrappers=1", str(source)],
                capture_output=True, text=True, check=True,
                timeout=timeout).stdout
            value = out.strip().split("=")[-1]
            num, _, den = value.partition("/")
            _FPS_CACHE[key] = float(num) / float(den) if den else float(num)
        except Exception:
            _FPS_CACHE[key] = FPS
    return _FPS_CACHE[key]


def snap_to_frame(t: float, source) -> float:
    """Nearest frame boundary at or before `t`, on the source's own grid."""
    fps = source_fps(source)
    return math.floor(t * fps + 1e-9) / fps


def format_ts(t: float) -> str:
    """Format a seek/duration timestamp for ffmpeg -ss/-t without loss.

    ``f"{x:g}"`` keeps 6 significant digits, so past ~1000 s it rounds to
    whole seconds -- usually UP, past the snapped frame, and input seek then
    drops that frame (e.g. snap_to_frame(1500) = 1499.9985 emitted as
    "-ss 1500"). repr() is the shortest string that round-trips the double
    exactly, so the emitted seek still lands on the snapped frame.
    """
    return repr(float(t))


_SIZE_CACHE: dict = {}


def source_size(source) -> tuple[int, int]:
    """Frame size of the first video stream, cached.

    The image-only path decodes rawvideo and reshapes by the frame's own
    (w, h); assuming the render size instead breaks on any other geometry --
    a truncated reshape that fails far from the cause.
    """
    key = str(source)
    if key not in _SIZE_CACHE:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=width,height",
             "-of", "csv=p=0:s=x", str(source)],
            capture_output=True, text=True, check=True).stdout
        w, _, h = out.strip().partition("x")
        _SIZE_CACHE[key] = (int(w), int(h))
    return _SIZE_CACHE[key]


# v360's id_fov is the DIAGONAL field of view, and a circular fisheye is
# inscribed in a square frame, so the frame diagonal spans sqrt(2) times the
# angle the circle does. Computed in ONE place, here.
DIAGONAL_FOV = math.sqrt(2.0)

STACK_ORDERS = {
    "rear_first": "[0:v:1][0:v:0]hstack=inputs=2,",
    "front_first": "[0:v:0][0:v:1]hstack=inputs=2,",
}


def resolve_input(geometry=None, input_projection=None, input_fov=None,
                  dual_stream=None, travel_yaw=None):
    """Resolve the input stage of the reproject filtergraph.

    Priority: an explicit kwarg wins over the camera profile; with neither,
    the registered model profile's geometry stands (so old callers render
    unchanged).
    Returns (projection, id_fov, dual_stream, travel_yaw, stack_order) where
    stack_order is a key of STACK_ORDERS or "single".

    Every returned value must end up IN the filtergraph -- a parameter that
    appears only in a signature does nothing (the input_fov lesson), which is
    what test_geometry asserts.
    """
    if geometry is not None:
        proj = (input_projection if input_projection is not None
                else geometry.projection)
        fov = (input_fov if input_fov is not None
               else DIAGONAL_FOV * geometry.lens_fov_deg)
        dual = (dual_stream if dual_stream is not None
                else geometry.lenses == 2)
        tyaw = travel_yaw if travel_yaw is not None else geometry.travel_yaw
        order = geometry.stack_order if dual else "single"
    else:
        # No geometry: fall back to the registered model profile (the
        # only model this tree serves), never a literal here.
        from steadycut.ingest.cameras.insta360_x4 import PROFILE as _MODEL
        proj = input_projection if input_projection is not None else "dfisheye"
        fov = (input_fov if input_fov is not None
               else DIAGONAL_FOV * _MODEL.lens.lens_fov_deg)
        dual = dual_stream if dual_stream is not None else True
        tyaw = travel_yaw if travel_yaw is not None else 0.0
        order = "rear_first" if dual else "single"
    return proj, fov, dual, tyaw, order


@dataclass(frozen=True)
class ControlPoint:
    """One knot of the camera path.  Angles in degrees, time in seconds."""

    t: float
    yaw: float = 0.0
    pitch: float = 0.0
    roll: float = 0.0
    fov: float = 100.0


def wrap_deg(angle):
    """Wrap angle(s) in degrees into v360's range, [-180, 180).

    v360 hard-errors beyond +-180 (measured: yaw=195 refuses with
    "Numerical result out of range"), so every euler value emitted to a
    filtergraph or a sendcmd file passes through here. Works on scalars
    and numpy arrays. In-range values pass through unchanged, bit for
    bit (the modulo form is not an identity in floating point).
    """
    a = np.asarray(angle, dtype=float)
    wrapped = (a + 180.0) % 360.0 - 180.0
    same = np.where((a >= -180.0) & (a < 180.0), a, wrapped)
    if np.ndim(angle) == 0:
        return float(same)
    return same


def unwrap_deg_series(vals_deg) -> np.ndarray:
    """Unwrap a degree series so consecutive samples take the short way.

    `np.unwrap` works in radians; this is the degree spelling used for
    every euler series before interpolation. A series that never
    approaches the seam is returned unchanged.
    """
    return np.degrees(np.unwrap(np.radians(np.asarray(vals_deg, dtype=float))))


def interp_angle_deg(times, knot_t, knot_deg) -> np.ndarray:
    """Linear-interpolate an angle series across the seam.

    Unwrap the knots, interpolate, wrap back into v360's range -- the
    one unwrap-interpolate-wrap sequence every euler emission path
    shares. A skier crossing from in front to behind the camera drives
    the view yaw through +-180; interpolating the wrapped values takes
    the long way round (a ~358-degree violent spin), while this takes
    the short way and keeps every emitted value in range.
    """
    unwrapped = np.unwrap(np.radians(np.asarray(knot_deg, dtype=float)))
    interp = np.interp(np.asarray(times, dtype=float),
                       np.asarray(knot_t, dtype=float), unwrapped)
    return wrap_deg(np.degrees(interp))


def lerp_bias_anchors(anchors, tv) -> float:
    """Lerp a [(t, unwrapped-deg)] anchor list at media time `tv`.

    The anchors must already be unwrapped (see unwrap_deg_series): this
    lerps raw numbers, so wrapped anchors crossing the seam interpolate
    the long way round. Clamps past the ends; a zero-length span holds
    its start. Split out so the CLI's --yaw-bias-track path is testable
    through this function instead of only through its helpers.
    """
    if tv <= anchors[0][0]:
        return anchors[0][1]
    for (t0, b0), (t1, b1) in zip(anchors, anchors[1:]):
        if tv <= t1:
            f = (tv - t0) / (t1 - t0) if t1 > t0 else 0.0
            return b0 + f * (b1 - b0)
    return anchors[-1][1]


def build_command_file(path: list[ControlPoint], per_frame: bool = True,
                       fps: float = 29.97) -> str:
    """Render control points as sendcmd commands.

    Two delivery modes, and the default matters:

    `per_frame=True` (the default) emits an ABSOLUTE command at frame cadence. This is
    the one that works.

    `per_frame=False` emits one interval per consecutive pair with `lerp(from, to, TI)`.
    **This mode is broken and must not be used.** Measured on a 5 s clip whose path swung
    only 1.65 / 10.05 / 2.99 degrees in yaw / pitch / roll over the whole window: the
    interval-lerp file spun the view about 150 degrees, swinging from looking straight
    down at the rider's helmet to looking up at the forest canopy, while the identical
    path delivered as absolute per-frame commands held the framing steady across the same
    three moments. So the fault is the delivery, not the path, the renderer or the stitch.
    `TI` evidently does not behave as an interval position across chained intervals. The
    earlier note here recorded that switching to absolute commands "made stabilisation
    worse" and reverted it - that comparison was made against this broken baseline and is
    therefore meaningless.

    One consequence worth stating: every multi-point render made while this mode was in
    use is suspect, including the stabilisation policy comparisons. Re-measure them on
    the per-frame delivery before trusting any of those numbers.
    """
    if not path:
        raise ValueError("camera path is empty")

    points = sorted(path, key=lambda p: p.t)

    # Telemetry starts slightly before the first video frame, so a path built
    # straight from it carries negative times.  Emitting those produces
    # intervals like "-1.000000--0.950000", and the leading minus collides
    # with the interval separator, which ffmpeg rejects outright.
    points = [p for p in points if p.t >= 0.0]
    if not points:
        raise ValueError("camera path has no control point at or after t=0")

    if len(points) == 1:
        only = points[0]
        yaw = wrap_deg(only.yaw)  # v360 range, see wrap_deg
        pitch = wrap_deg(only.pitch)
        roll = wrap_deg(only.roll)
        return (
            f"{only.t:.6f} v360@view yaw {yaw:.4f};\n"
            f"{only.t:.6f} v360@view pitch {pitch:.4f};\n"
            f"{only.t:.6f} v360@view roll {roll:.4f};\n"
            f"{only.t:.6f} v360@view h_fov {only.fov:.4f};\n"
        )

    ts = np.array([p.t for p in points], dtype=float)
    if per_frame:
        lines = []
        times = np.arange(0.0, ts[-1] + 1e-9, 1.0 / fps)
        for name, attr in (("yaw", "yaw"), ("pitch", "pitch"),
                           ("roll", "roll"), ("h_fov", "fov")):
            vals = np.array([getattr(p, attr) for p in points], dtype=float)
            if name in ("yaw", "pitch", "roll"):
                # Angles wrap: interpolate on the unwrapped series (a trend
                # that ramps through +-180 would otherwise snap across the
                # cut mid-window), then wrap back into v360's range. One
                # shared helper owns the sequence; see interp_angle_deg.
                vals = interp_angle_deg(times, ts, vals)
            else:
                vals = np.interp(times, ts, vals)
            lines.extend(f"{tt:.6f} v360@view {name} {vv:.4f};" for tt, vv in zip(times, vals))
        return "\n".join(lines) + "\n"

    lines = []
    for start, end in zip(points, points[1:]):
        if end.t <= start.t:
            continue
        span = f"{start.t:.6f}-{end.t:.6f}"
        for name, a, b in (
            ("yaw", start.yaw, end.yaw),
            ("pitch", start.pitch, end.pitch),
            ("roll", start.roll, end.roll),
            ("h_fov", start.fov, end.fov),
        ):
            lines.append(f"{span} [expr] v360@view {name} 'lerp({a:.4f},{b:.4f},TI)';")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------- shift lens
#
# Shift-lens framing (subject-track serving only): the virtual camera
# axis is levelled (slot pitch blended toward 0) and the composition a
# pitched axis would have given is restored by cropping a window out
# of an enlarged canvas -- the photographic shift-lens manoeuvre.
# A level axis puts the vertical vanishing point at infinity, which
# removes the tan(pitch) keystone term that leans verticals at the
# frame thirds in a pitched render; the crop shift restores the
# subject's row so the composition does not change with it.
#
# The slot transform rotates the banked camera basis about the
# camera-RIGHT axis (the new camera's x axis) by alpha_eff times
# the angle that brings the forward axis to horizontal (Euler
# pitch' = 0, right vector unchanged). That angle is
# atan(-sin(pitch) / (cos(roll)*cos(pitch))) in slot terms: the
# forward axis's sphere elevation is sin(pitch) regardless of
# roll, but the up axis's sphere-elevation component is
# cos(roll)*cos(pitch), so rotating about camera-right to zero
# the forward elevation takes this angle, not -pitch (the two
# coincide only at zero roll). The levelling equation has two
# solutions modulo 180 deg; atan gives the short-way representative
# in (-90, 90], which keeps the original axis in front of the new
# camera (c_z = cos(theta) > 0), whereas the long-way atan2
# representative exceeds 90 deg when cos(roll) < 0 and swings the
# forward axis through the nadir to the opposite horizontal
# direction. A rotation about camera-right
# leaves every vector's camera-x component unchanged, so a
# gravity-levelled banked slot (gravity x-component 0 in camera
# coords) stays gravity-levelled at ANY roll: the gravity horizon
# keeps its banked tilt. Retaining Euler yaw/roll and zeroing
# only pitch does not: at large roll it rotates the gravity
# horizon by tens of degrees (measured ~19 deg mean at large
# pitch+roll slots) while leaving the sphere-equator chord it was
# pinned against unchanged. The new Euler yaw'/roll' are solved
# from the rotated basis (shift_lens_slot); yaw' generally
# differs from banked yaw.
#
# The crop origin per point is where the ORIGINAL axis lands in the
# new camera, computed exactly from the slot composition
# (view_matrix, the measured v360 Rz Rx Ry(-yaw)): with the original
# axis direction f and the new slot matrix M_new, f's new-camera
# coordinates are c = M_new @ f, and its canvas pixel is
# (Wc/2 + fx*c_x/c_z, Hc/2 - fy*c_y/c_z). For a right-axis rotation
# c = (0, -sin(theta), cos(theta)) with theta the applied rotation
# angle, so dx is identically 0 at every roll (no roll coupling
# into the crop x) and dy = fy*tan(theta), reducing to the closed
# form y0 = (Hc-H)/2 - fy*tan(alpha*pitch) at zero roll. The
# canvas preserves fx AND fy of the output (canvas fovs derived
# from the same focals), sized from the largest per-point shift so
# the crop window never leaves it; a shift whose applied
# rotation would exceed the standing angular bound is capped
# by reducing that point's alpha (a partial rotation angle +
# partial shift, the same scaling) -- see plan_shift_lens.

def _focal_px(fov_deg, width, height):
    """(fx, fy) in pixels for a v360 flat of `fov_deg` horizontal fov.

    fy follows the renderer's own v_fov convention (v_fov =
    fov * height / width, degrees), so the pair matches the focals
    the static graph actually renders with.
    """
    fx = (width / 2.0) / math.tan(math.radians(float(fov_deg)) / 2.0)
    v_fov = float(fov_deg) * height / width
    fy = (height / 2.0) / math.tan(math.radians(v_fov) / 2.0)
    return fx, fy


def _level_angle_deg(point):
    """Rotation about camera-right (deg) levelling `point`'s forward axis.

    In slot terms atan(-sin(pitch) / (cos(roll) * cos(pitch))): the
    forward row of view_matrix is (cos(pitch)*sin(yaw),
    sin(pitch), cos(pitch)*cos(yaw)) and the up row's middle
    component is cos(roll)*cos(pitch), so Rx(theta) applied in
    camera coords zeroes the new forward row's middle component
    (Euler pitch' = 0) exactly at this theta. Equals -pitch at
    zero roll; at large roll it is larger in magnitude (the up
    axis is already rotated away from sphere-up by the roll).
    The equation's two solutions differ by 180 deg; atan returns
    the short-way representative in (-90, 90], so the original
    axis stays in front of the new camera (c_z = cos(theta) > 0)
    even when cos(roll) < 0, where the long-way atan2 representative
    would exceed 90 deg and swing the forward axis through the
    nadir to the opposite horizontal direction (c_z < 0). Either
    representative zeroes pitch' and preserves every vector's
    camera-x component (gravity included), since both are rotations
    about camera-right.
    """
    p = math.radians(float(point.pitch))
    r = math.radians(float(point.roll))
    denom = math.cos(r) * math.cos(p)
    if denom == 0.0:
        return math.copysign(90.0, -math.sin(p)) if math.sin(p) else 0.0
    return math.degrees(math.atan(-math.sin(p) / denom))


def _shift_lens_matrix(point, alpha_eff):
    """Banked view matrix rotated about camera-right by alpha*angle.

    Rx(alpha * _level_angle_deg(point)) @ view_matrix(point): a
    camera-coords x-rotation, so the right row is unchanged and
    every vector's camera-x component (gravity included) is
    preserved exactly. At alpha_eff=1 the result's Euler pitch
    is 0 (forward brought to horizontal).
    """
    from steadycut.framing.subject_coords import view_matrix
    th = math.radians(float(alpha_eff) * _level_angle_deg(point))
    c, s = math.cos(th), math.sin(th)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])
    return rx @ view_matrix(point.yaw, point.pitch, point.roll)


def shift_lens_slot(point, alpha_eff):
    """(yaw, pitch, roll) of `point` rotated about camera-right.

    The v360 Euler triple of _shift_lens_matrix(point, alpha_eff),
    solved from that matrix (pitch' from the forward row, yaw'
    from its azimuth, roll' from the residual Rz). At
    alpha_eff=0 the banked triple is returned unchanged (exact
    objects' values, no extraction round-trip); at alpha_eff=1
    pitch' is 0 and yaw'/roll' generally differ from banked.
    Reconstruction is pinned in test_shift_lens over a triple
    grid (view_matrix of the result equals the rotated matrix).
    """
    if not alpha_eff:
        return float(point.yaw), float(point.pitch), float(point.roll)
    from steadycut.framing.subject_coords import view_matrix
    m = _shift_lens_matrix(point, alpha_eff)
    pitch = math.degrees(math.asin(float(np.clip(m[2, 1], -1.0, 1.0))))
    yaw = math.degrees(math.atan2(float(m[2, 0]), float(m[2, 2])))
    # Residual Rz(roll') = M' @ (Rx(pitch') Ry(-yaw'))^T, with
    # view_matrix(yaw', pitch', 0) == Rx(pitch') Ry(-yaw').
    rz = m @ view_matrix(yaw, pitch, 0.0).T
    roll = math.degrees(math.atan2(float(rz[1, 0]), float(rz[0, 0])))
    return wrap_deg(yaw), pitch, wrap_deg(roll)


def shift_lens_offsets(point, size, alpha_eff):
    """Canvas pixel offset of `point`'s axis under the levelled slot.

    Returns (dx, dy): the original axis direction, projected in
    the new camera (basis rotated about camera-right by
    alpha_eff * the levelling angle), relative to the canvas
    centre in pixels (dy positive down). dx is identically 0
    (right-axis rotation: c = (0, -sin(theta), cos(theta))) and
    dy = fy*tan(theta). Zero at alpha_eff=0 by construction.
    """
    from steadycut.framing.subject_coords import yaw_pitch_to_dir
    width, height = size
    fx, fy = _focal_px(point.fov, width, height)
    f = yaw_pitch_to_dir(point.yaw, point.pitch)
    c = _shift_lens_matrix(point, alpha_eff) @ f
    if c[2] <= 1e-9:
        # Original axis at/behind the new camera plane (only when
        # the applied rotation reaches 90 deg): no finite crop can
        # centre it, so report unbounded shifts and let the cap
        # reduce alpha.
        return (math.inf * (1 if c[0] >= 0 else -1),
                math.inf * (1 if c[1] <= 0 else -1))
    dx = fx * float(c[0]) / float(c[2])
    # The rotation about camera-right makes dx identically 0; the
    # matrix path leaves ~1e-15 px of dust, snapped so the canvas
    # is not widened by a rounding artefact.
    if abs(dx) < 1e-9:
        dx = 0.0
    return dx, -fy * float(c[1]) / float(c[2])


def shift_lens_feet_alpha(pitch_deg, feet_elev_deg, fov_deg, width,
                          height, alpha=1.0, margin_px=0.0):
    """Largest shift-lens alpha keeping a feet ray in frame (pure geometry).

    The feet ray is modelled in the axis vertical plane: a direction
    at elevation `feet_elev_deg` on the axis azimuth. Its output row
    under alpha is H/2 - fy*(tan(alpha*pitch + (feet-pitch)) -
    tan(alpha*pitch)), which at alpha=0 is the unshifted row. If the
    requested alpha puts that row below H - margin_px, bisect alpha
    down toward 0 (monotonic for the pitched-down serving geometry:
    the row falls as alpha falls). If the feet are already out of frame at
    alpha=0 the shift cannot help and 0 is returned.

    Serving tracks carry no bounding box (centre-only), so serving
    passes no feet elevation and this guard does not run there; the
    helper exists so a future bbox-bearing track can cap the shift
    per point instead of discovering at render time that the crop
    leaves the frame.
    """
    _, fy = _focal_px(fov_deg, width, height)
    limit = height - float(margin_px)

    def feet_row(a):
        rel = math.radians(a * pitch_deg + (feet_elev_deg - pitch_deg))
        return (height / 2.0
                - fy * (math.tan(rel) - math.tan(math.radians(a * pitch_deg))))

    if feet_row(0.0) > limit:
        return 0.0
    if feet_row(alpha) <= limit:
        return float(alpha)
    lo, hi = 0.0, float(alpha)
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if feet_row(mid) <= limit:
            lo = mid
        else:
            hi = mid
    return lo


# Standing bound on the applied shift rotation (see _capped_alpha).
_SHIFT_LENS_MAX_ANGLE_DEG = 20.0


def _capped_alpha(point, size, alpha_req):
    """Largest alpha <= alpha_req with |dx| <= W and |dy| <= fy*tan(20deg).

    dy = fy*tan(alpha * levelling angle) is monotonic in alpha
    for the short-way levelling angle (|theta| <= 90 deg, so
    alpha*theta stays within (-90, 90] for alpha in [0, 1] and
    reaches the unbounded-offsets point only at the 90 deg
    endpoint), so bisection on the two component caps finds the
    boundary. alpha=0 always satisfies the caps (offsets are
    zero there).

    The 20-degree bound on the applied rotation is a standing
    invariant, not a frame-size fit: cropping the output window
    from the enlarged canvas is a rectilinear projection about
    the canvas axis, so delivered scale at the original axis
    (where the subject sits) stretches by sec(theta) across and
    sec^2(theta) along the shift direction. Bounding
    |alpha*theta| <= 20 deg bounds that stretch (sec^2 ~= 1.13)
    at any slot pitch or roll, however far the slot itself
    points from horizontal.
    """
    width, height = size
    _, fy = _focal_px(point.fov, width, height)
    max_dy = fy * math.tan(math.radians(_SHIFT_LENS_MAX_ANGLE_DEG))

    def ok(a):
        dx, dy = shift_lens_offsets(point, size, a)
        return abs(dx) <= width and abs(dy) <= max_dy

    if ok(alpha_req):
        return float(alpha_req)
    lo, hi = 0.0, float(alpha_req)
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if ok(mid):
            lo = mid
        else:
            hi = mid
    return lo


@dataclass(frozen=True)
class ShiftLensPlan:
    """A shift-lens transform of a whole path, ready for the graph.

    `points` carry the canvas h_fov in their fov slot: build_command_
    file emits a per-frame h_fov from point.fov, which would override
    the canvas h_fov in the static graph and refocal the enlarged
    canvas (the carry is regression-pinned in test_shift_lens).
    `crop_origins` are (t, x0, y0) floats on the points clock.
    """
    points: list
    crop_origins: list
    canvas_size: tuple
    canvas_v_fov: float
    alphas: list
    max_shift_px: tuple


def plan_shift_lens(path, size, alpha=1.0, coverage=None,
                    feet_elevations=None, coverage_taper=None):
    """Per-point shift-lens transform of `path` at output `size`.

    Inside `coverage` (a (t0, t1) pair on the points clock; None =
    every point) each slot's basis is rotated about camera-right
    by `alpha` times its levelling angle (1 = forward brought to
    horizontal, Euler pitch' = 0; see shift_lens_slot), reduced
    per point by the feet guard (when `feet_elevations`, a parallel
    sequence of feet-ray elevations in degrees or None per point,
    is given) and by the shift cap. The camera-right vector is
    retained exactly, so gravity levelling is preserved at any
    roll; Euler yaw'/roll' are re-solved, not retained. Outside
    coverage alpha is 0: the slot is unchanged but still rides the
    enlarged canvas at the preserved focals, cropped at the canvas
    centre, so the delivered framing matches the unshifted one.

    `coverage_taper` (entry_s, exit_s) makes alpha ride the
    coverage taper weight instead of stepping at the edges: the
    same smoothstep windows `apply_absolute_aim` blends rotations
    over (ending at the coverage start, mirrored at the exit), so
    the shift grows and decays with the aim it serves. None keeps
    the hard coverage step.
    """
    width, height = size
    points = sorted((p for p in path if p.t >= 0.0), key=lambda p: p.t)
    if not points:
        raise ValueError("camera path has no control point at or after t=0")
    if feet_elevations is not None and len(feet_elevations) != len(points):
        raise ValueError("feet_elevations must be parallel to the "
                         "t>=0 path points")

    alphas = []
    offsets = []
    taper_weight = None
    if coverage_taper is not None:
        from steadycut.framing.subject_coords import (
            coverage_taper_weight as taper_weight)
    for i, p in enumerate(points):
        if coverage is None:
            a = float(alpha)
        elif taper_weight is not None:
            a = float(alpha) * taper_weight(
                float(p.t), coverage, coverage_taper)
        else:
            a = float(alpha) if (
                coverage[0] <= p.t <= coverage[1]) else 0.0
        if a > 0.0 and feet_elevations is not None \
                and feet_elevations[i] is not None:
            a = shift_lens_feet_alpha(
                p.pitch, float(feet_elevations[i]), p.fov,
                width, height, alpha=a)
        if a > 0.0:
            a = _capped_alpha(p, size, a)
        alphas.append(a)
        offsets.append(shift_lens_offsets(p, size, a))

    max_dx = max((abs(d[0]) for d in offsets), default=0.0)
    max_dy = max((abs(d[1]) for d in offsets), default=0.0)
    canvas_w = width + 2 * int(math.ceil(max_dx))
    canvas_h = height + 2 * int(math.ceil(max_dy))

    # canvas_v_fov is a single static graph value, derived from the
    # first point's fy. This assumes every point carries the same
    # fov (the CLI passes one fov for the whole path); per-point fy
    # in shift_lens_offsets would otherwise disagree with the
    # rendered canvas fy if fov varied along the path.
    fx0, fy0 = _focal_px(points[0].fov, width, height)
    canvas_v_fov = math.degrees(
        2.0 * math.atan2(canvas_h, 2.0 * fy0))

    new_points = []
    origins = []
    for p, a, (dx, dy) in zip(points, alphas, offsets):
        fx, _fy = _focal_px(p.fov, width, height)
        canvas_h_fov = math.degrees(
            2.0 * math.atan2(canvas_w, 2.0 * fx))
        yaw2, pitch2, roll2 = shift_lens_slot(p, a)
        new_points.append(replace(
            p, yaw=yaw2, pitch=pitch2, roll=roll2, fov=canvas_h_fov))
        origins.append((p.t, (canvas_w - width) / 2.0 + dx,
                        (canvas_h - height) / 2.0 + dy))
    return ShiftLensPlan(
        points=new_points, crop_origins=origins,
        canvas_size=(canvas_w, canvas_h), canvas_v_fov=canvas_v_fov,
        alphas=alphas, max_shift_px=(float(max_dx), float(max_dy)))


def build_crop_command_file(origins, fps: float = 29.97) -> str:
    """Per-frame absolute crop@view sendcmd commands from crop origins.

    `origins` is a [(t, x0, y0), ...] sequence on the delivery clock.
    Same delivery doctrine as build_command_file: absolute commands
    at frame cadence (the interval-lerp mode is broken there and is
    not offered here), x and y as separate command lines, values
    rounded to whole pixels (crop origins are integer in the graph).
    """
    if not origins:
        raise ValueError("crop origins are empty")
    pts = sorted((o for o in origins if o[0] >= 0.0), key=lambda o: o[0])
    if not pts:
        raise ValueError("crop origins have no point at or after t=0")
    if len(pts) == 1:
        t, x, y = pts[0]
        return (f"{t:.6f} crop@view x {x:.0f};\n"
                f"{t:.6f} crop@view y {y:.0f};\n")
    ts = np.array([o[0] for o in pts], dtype=float)
    times = np.arange(0.0, ts[-1] + 1e-9, 1.0 / fps)
    lines = []
    for name, idx in (("x", 1), ("y", 2)):
        vals = np.interp(times, ts, [o[idx] for o in pts])
        lines.extend(f"{tt:.6f} crop@view {name} {vv:.0f};"
                     for tt, vv in zip(times, vals))
    return "\n".join(lines) + "\n"


def mask_input_args(mask_path, fps):
    """ffmpeg input args for the sphere mask ([2:v] in the blend graph).

    A still mask PNG rides looped at the video rate; a per-segment
    mask track (segment_trim_masks, ffv1 video at the source rate,
    frame 0 = window start) rides as a plain video input -- `-loop`
    is an image2 input option and ffmpeg refuses it on video files.
    """
    p = Path(mask_path)
    if p.suffix.lower() == ".png":
        return ["-loop", "1", "-framerate", str(fps), "-i", str(p)]
    return ["-i", str(p)]


def render(
    source: str | Path,
    output: str | Path,
    path: list[ControlPoint],
    size: tuple[int, int] = (1920, 1080),
    input_projection: str | None = None,
    input_fov: float | None = None,
    crf: int = 18,
    preset: str = "medium",
    duration: float | None = None,
    start: float | None = None,
    dual_stream: bool | None = None,
    travel_yaw: float | None = None,
    sphere_size: tuple[int, int] = (2048, 1024),
    geometry=None,
    dry_run: bool = False,
    stitch=None,
    frames: int | None = None,
    include_audio: bool = True,
    horizon_lock: bool = False,
    horizon_pred_up=None,
    horizon_coverage=None,
    shift_lens: bool = False,
    shift_lens_coverage=None,
    shift_lens_alpha: float = 1.0,
    shift_lens_coverage_taper=None,
) -> list[str]:
    """Reproject `source` along `path` and encode to `output`.

    The input stage (projection, id_fov, stream stacking, mount yaw) comes
    from `geometry` -- the camera profile's LensGeometry -- with explicit
    kwargs overriding it and the X4-era defaults standing in for callers that
    pass neither. See resolve_input.

    Camera-original `.insv` keeps the two fisheyes in separate video tracks,
    so they must be stacked side by side before `v360` sees them; only
    pre-stitched files carry both in one frame (dual_stream False).

    `travel_yaw` is where the direction of travel sits in the sphere, in v360
    coordinates, for a camera NOT mounted the usual way round. It defaults to 0
    because the fisheye stack order already puts travel at yaw 0 for a normally
    mounted camera. Set it to 180 for a camera mounted the other way; the view
    yaw is then offset by -travel_yaw so the framing follows the mount. Pitch
    works at every yaw including +-180 (re-measured 71.3 vs 45.9 mean pixel
    diff at yaw 180 vs 0 on ffmpeg 8.1.3), so no sphere reorientation is needed.

    `horizon_lock` (subject-track serving only; default off so every
    other caller renders bit-identical) adds the pixel corrective
    layer from render.horizon_lock: sparse sphere-up fits on the
    baked lens tracks are gated, smoothed in the sphere frame, and
    projected per frame into the roll slots before the command file
    is written. The correction acts only inside `horizon_coverage`
    (the absolute-aim interval on the delivery clock, tapered at
    its edges); without a coverage interval the layer stays off
    and the record says why. Any measurement failure degrades to
    the uncorrected path. The outcome is recorded on
    render.horizon_record next to stitch_record.

    `shift_lens` (subject-track serving only; default off so every
    other caller renders bit-identical) level-axes the slot inside
    `shift_lens_coverage` (alpha-blended by `shift_lens_alpha`,
    1 = forward brought to horizontal by a rotation about
    camera-right; the right vector is retained exactly, so
    gravity levelling is preserved at any roll, and Euler
    yaw'/roll' are re-solved) and restores the composition by
    cropping an fx/fy-preserved enlarged canvas (see
    plan_shift_lens): the stage-two graph
    renders the canvas, then a per-frame crop@view sendcmd (same
    absolute-command doctrine as the v360 commands) positions the
    output window. Alpha rides the coverage taper when
    `shift_lens_coverage_taper` (entry_s, exit_s) is given, so the
    shift itself blends in and out with the aim instead of
    stepping at the coverage edges. The outcome is recorded on
    render.shift_lens_record. Serving tracks are centre-only (no
    subject bounding box), so no feet guard can apply in serving:
    the applied rotation is capped at 20 degrees per point
    (alpha reduced there) and bottom foreground content can still
    leave the frame -- the documented limitation the cert carries.

    Returns the ffmpeg argument list, so a caller can inspect or re-run the
    exact command.  With dry_run set nothing is executed.

    `frames` bounds the output to exactly that many video frames (segmented
    proxies: the segment IS the frame window, so the bound is exact, not the
    +5 slack the duration-derived cap uses). `include_audio` drops the audio
    map (segmented proxies are video-only: AAC priming adds ~21 ms of
    leading offset per segment, which would skew every boundary).
    """
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg not found on PATH")

    source, output = Path(source), Path(output)
    width, height = size
    proj, fov, dual, tyaw, order = resolve_input(
        geometry, input_projection, input_fov, dual_stream, travel_yaw)

    # Fold the mount offset into the view yaw, once, up front: the flat stage
    # below then reads the unrotated sphere directly and there is no second
    # equirect pass. The sign is measured, not guessed: at travel_yaw=90 a -90
    # view offset reproduces the old two-pass render (mean diff 4.5, at the 4.0
    # equirect-resample floor) while +90 lands 54.9 away, looking the opposite
    # way. travel_yaw=0 skips this, so that path renders bit-identical.
    if tyaw:
        path = [replace(p, yaw=wrap_deg(p.yaw - tyaw)) for p in path]

    # Snap the seek to the source's frame grid and re-reference the path to it.
    #
    # -ss is an INPUT seek, so the first output frame is the one CONTAINING
    # `start`, while a path built from telemetry has t=0 at `start` itself. The
    # gap is the sub-frame phase of `start`, and it is a real misalignment of the
    # correction against the video: measured on far-field motion, a start with
    # phase 0.287 of a frame gave a correction WORSE than no correction at all,
    # while a start with phase 0.006 gave 32 percent better. Snapping makes the
    # alignment deterministic, and shifting the path by the same amount keeps the
    # correction referenced to the frame that actually comes out first.
    if start is not None:
        snapped = snap_to_frame(start, source)
        if snapped != start:
            delta = start - snapped
            if abs(delta) < 1e-9:
                # Float dust, not a sub-frame phase (a frame is ~33 ms):
                # the caller already targeted this frame, so there is
                # nothing to re-reference the path to. Shifting by dust
                # would push a t=0 control point below zero and trip the
                # at-or-after-t=0 gate below.
                start = snapped
            else:
                path = [replace(p, t=p.t + delta) for p in path]
                start = snapped
                if horizon_pred_up is not None:
                    # Same re-reference as the path: pred times ride
                    # the delivery clock from here on.
                    _pt, _pd = horizon_pred_up
                    import numpy as _np
                    horizon_pred_up = (_np.asarray(_pt, float) + delta,
                                       _pd)
                if horizon_coverage is not None:
                    # Coverage rides the delivery clock too.
                    horizon_coverage = (float(horizon_coverage[0]) + delta,
                                        float(horizon_coverage[1]) + delta)

    # The static filter options need a point inside the clip, since a path
    # built from telemetry can begin slightly before the first frame.
    start_points = sorted((p for p in path if p.t >= 0.0), key=lambda p: p.t)
    if not start_points:
        raise ValueError("camera path has no control point at or after t=0")
    first = start_points[0]

    if stitch is None:
        from steadycut.render.stitch import StitchSpec
        stitch = StitchSpec()
    # Default is the blend path (StitchSpec default): the legacy
    # single-pass seam ships a hard edge + rim-blue line. Blend costs
    # ~4x legacy warm and ~9x on a fresh window (per-window tone fit),
    # not the ~20 min/6 s figure (see steadycut.render.stitch for
    # the qualified numbers). Callers that render many windows and
    # cannot see the seam pass method="legacy" explicitly.
    use_blend = dual and proj == "dfisheye" and getattr(
        stitch, "method", "blend") == "blend"
    if use_blend:
        from steadycut.render.stitch import measure_gain, sphere_filtergraph
        if stitch.gain is not None:
            gain = stitch.gain
        elif dry_run:
            from steadycut.render.stitch import GAIN_DEFAULT
            gain = GAIN_DEFAULT
        else:
            gain = measure_gain(str(source),
                                t=start if start is not None else 5.0)
        gain_measured = stitch.gain is None
        # static tone fields (edge+residual, rep frame): no per-frame cost,
        # skipped on dry runs (measurement reads pixels; dry runs print).
        # B2-video (3,8] stage: fit at the window START (delivery t), the
        # same cache key the blend block measured on — one fit, used twice.
        tone = None
        tone_info = None
        if not dry_run:
            from steadycut.render.stitch import tone_fields
            t_rep = start if start is not None else 5.0
            tone, tone_info = tone_fields(str(source), stitch, gain,
                                          t_rep, sphere_size)
        serving_prep = None
        mask_override = None
        if dry_run:
            serving_prep = {"dry_run": True,
                            "rim_trim_bin": getattr(stitch,
                                                     "rim_trim_bin", 92)}
        elif getattr(stitch, "trim_certs", True):
            from steadycut.render.stitch import segment_trim_masks
            # Effective snapped bake start: `start` was already snapped
            # to the frame grid above; None = bake from frame 0 (0.0),
            # never a representative-frame guess. Segment edges and
            # cert probes are bake-relative to this instant.
            effective_start = (snap_to_frame(start, source)
                               if start is not None else 0.0)
            mask_override, serving_prep = segment_trim_masks(
                str(source), stitch, gain, effective_start, duration,
                f"{source_fps(str(source)):g}", sphere_size)
        else:
            serving_prep = {"applied": False,
                            "reason": "trim_certs off",
                            "rim_trim_bin": getattr(stitch,
                                                    "rim_trim_bin", 92)}
        sfg, mask_path = sphere_filtergraph(stitch, gain, sphere_size,
                                            tone=tone,
                                            mask_override=mask_override)
        if dry_run:
            lens_a = Path("baked-lens-A.mp4")
            lens_b = Path("baked-lens-B.mp4")
        else:
            from steadycut.render.stitch import bake_lens_tracks
            bake_dir = Path(tempfile.mkdtemp(prefix="steadycut-stitch-"))
            lens_a, lens_b = bake_lens_tracks(
                str(source), stitch, gain,
                snap_to_frame(start, source) if start is not None else None,
                duration, bake_dir, fps=f"{source_fps(str(source)):g}")
        # Pixel horizon-lock (subject-track serving): measure the
        # sphere-up correction on the just-baked lens tracks and
        # rewrite the path dense+corrected BEFORE the command file.
        # Degrade-safe: any failure leaves `path` untouched and the
        # record says why -- the render is then the uncorrected one.
        horizon_record = {"applied": False, "reason": "not requested"}
        if horizon_lock:
            if dry_run:
                horizon_record = {"applied": False, "reason": "dry run"}
            else:
                try:
                    from steadycut.render.horizon_lock import (
                        measure_and_correct)
                    horizon_record, path = measure_and_correct(
                        path, lens_a, lens_b, stitch, gain,
                        source_fps(str(source)), duration,
                        pred_up=horizon_pred_up, tone=tone,
                        mask_override=mask_override,
                        coverage=horizon_coverage)
                    if horizon_record.get("applied"):
                        # Static v360 options below take the first
                        # point; after a dense corrected rewrite that
                        # is the t=0 grid point, not the knot point.
                        first = path[0]
                except Exception as exc:
                    horizon_record = {
                        "applied": False,
                        "reason": f"measurement failed: {exc}"}
        # Cert fallback: an explicit spec pair differing from the model
        # nominal defaults did not come from the model fallback, so it
        # certs as "spec"; a default/None pair is the model nominal
        # pair resolved downstream and certs as "model-fallback".
        from steadycut.render.stitch import LENS_FOV_A, LENS_FOV_B
        _fa = getattr(stitch, "lens_fov_a", None)
        _fb = getattr(stitch, "lens_fov_b", None)
        _spec_pair = ((_fa is not None and _fa != LENS_FOV_A)
                      or (_fb is not None and _fb != LENS_FOV_B))
        stitch_record = {
            "method": "blend", "gain": [round(g, 4) for g in gain],
            "gain_measured": gain_measured,
            "lens_fov": [stitch.lens_fov_a, stitch.lens_fov_b],
            "fov_source": (getattr(stitch, "fov_source", None)
                           or ("spec" if _spec_pair
                               else "model-fallback")),
            "superseded_optics": list(
                getattr(stitch, "superseded_optics", ()) or ()),
            "roll_b_deg": float(getattr(stitch, "roll_b_deg", 0.0)),
            "yaw_b_deg": float(getattr(stitch, "yaw_b_deg", 0.0)),
            "seam_bias_deg": float(getattr(stitch, "seam_bias_deg", 0.0)),
            "ramp_deg": stitch.ramp_deg,
            "deflare_poly": list(stitch.deflare_poly),
            "deflare_scale": getattr(stitch, "deflare_scale", None),
            "tone": tone_info,
            "serving_prep": serving_prep,
            "optics_id": getattr(stitch, "optics_id", None),
            "seam": getattr(stitch, "seam", "meridian")}
    else:
        stitch_record = {"method": "legacy"}
        horizon_record = {"applied": False,
                          "reason": ("not requested" if not horizon_lock
                                     else "legacy stitch: no sphere tap")}
    render.stitch_record = stitch_record
    render.horizon_record = horizon_record

    # Shift-lens (subject-track serving): transform the path at the
    # stage-two site -- after the horizon-lock rewrite above, before
    # the command file -- so the levelled slots and the canvas-fov
    # carry are what the graph emits. Degrade-safe like the lock:
    # any failure leaves `path` untouched and the record says why.
    shift_record = {"applied": False, "reason": "not requested"}
    eff_width, eff_height = width, height
    eff_v_fov = first.fov * height / width
    crop_origins = None
    if shift_lens:
        try:
            plan = plan_shift_lens(
                path, size, alpha=shift_lens_alpha,
                coverage=shift_lens_coverage,
                coverage_taper=shift_lens_coverage_taper)
            path = plan.points
            first = path[0]
            eff_width, eff_height = plan.canvas_size
            eff_v_fov = plan.canvas_v_fov
            crop_origins = plan.crop_origins
            # alpha range over covered points only: out-of-coverage
            # points carry alpha 0 by construction and would drag
            # alpha_min to 0 regardless of any cap inside coverage.
            _cov = shift_lens_coverage
            _covered = [a for a, p_ in zip(plan.alphas, plan.points)
                        if _cov is None or _cov[0] <= p_.t <= _cov[1]]
            shift_record = {
                "applied": True,
                "canvas": [plan.canvas_size[0], plan.canvas_size[1]],
                "alpha_requested": float(shift_lens_alpha),
                "alpha_min": (round(min(_covered), 4)
                              if _covered else None),
                "alpha_max": (round(max(_covered), 4)
                              if _covered else None),
                "max_shift_px": [round(v, 1) for v in plan.max_shift_px],
                "coverage": (list(shift_lens_coverage)
                             if shift_lens_coverage is not None else None),
                "coverage_taper": (
                    list(shift_lens_coverage_taper)
                    if shift_lens_coverage_taper is not None else None),
                "feet_guard": ("centre-only track (no bbox): "
                               "canvas cap only -- bottom foreground "
                               "content can leave the frame"),
            }
        except Exception as exc:
            shift_record = {
                "applied": False,
                "reason": f"shift-lens plan failed: {exc}"}
    render.shift_lens_record = shift_record

    commands = build_command_file(path, fps=source_fps(str(source)))
    handle = tempfile.NamedTemporaryFile(
        "w", suffix=".cmd", delete=False, encoding="utf-8"
    )
    with handle:
        handle.write(commands)
    command_file = Path(handle.name)

    crop_command_file = None
    if crop_origins is not None:
        crop_handle = tempfile.NamedTemporaryFile(
            "w", suffix=".cmd", delete=False, encoding="utf-8"
        )
        with crop_handle:
            crop_handle.write(build_crop_command_file(
                crop_origins, fps=source_fps(str(source))))
        crop_command_file = Path(crop_handle.name)

    # sendcmd feeds the filter downstream of it, so it must precede v360.
    #
    # The input fisheye field of view is passed through as id_fov. Each lens
    # sees MORE than 180 degrees, so their images overlap; leaving v360 at its
    # 180 degree default draws that overlap twice and leaves a seam and a dark
    # curved region where the two are joined.
    #
    # The default is 256.5 degrees, which is sqrt(2) times the calibrated lens
    # field of view, and the sqrt(2) is v360's convention rather than a fudge:
    # id_fov is the DIAGONAL field of view, and the fisheye circle is inscribed
    # in a square frame, so the frame diagonal spans sqrt(2) times the angle the
    # circle does. The camera's own calibration reports per-lens fields of view of
    # 182.15 and 180.58 degrees (two independent calibration strings in the
    # makernotes agree to within 0.02 degrees), against a mean of 181.37.
    #
    # Confirmed by confirm_stitch_fov.py, which measures the black fraction of
    # the lower frame: 0.50 at 180 degrees, 0.14 at 205, 0.048 at 256.5. The old
    # value leaves half the lower frame black because the stitcher reaches past
    # the lens circle into the void around it; the visible artefact is the lens
    # edge itself, with its chromatic fringe. The two lenses need slightly
    # DIFFERENT values and v360 takes one, so some asymmetry remains.
    reproject = (
        f"sendcmd=f='{command_file}',"
        f"v360@view=input={proj}:output=flat:id_fov={fov}"
        f":h_fov={first.fov}:v_fov={eff_v_fov}"
        # Static options are validated like commands: v360 refuses angles
        # beyond +-180 outright, so the seam-crossing first point is
        # wrapped here exactly as the command file wraps it.
        f":w={eff_width}:h={eff_height}"
        f":yaw={wrap_deg(first.yaw)}:pitch={wrap_deg(first.pitch)}:roll={wrap_deg(first.roll)}"
        # reset_rot=1 is REQUIRED here, not cosmetic. v360's process_command()
        # zeroes yaw, pitch and roll on EVERY sendcmd command unless reset_rot is
        # set, so without it each command composes relatively onto the running
        # orientation instead of replacing it absolutely (measured: histories
        # converge to 0.00 with reset_rot, diverge by 56.15 without). Left at
        # the default, a multi-angle path drifts with its own history.
        f":reset_rot=1:interp=lanczos"
    )

    # Shift-lens crop stage: a second sendcmd (same absolute-command
    # doctrine) drives crop@view's per-frame origin on the enlarged
    # canvas; the static origin is the first knot's, exactly as the
    # static v360 options above take the first point. Clamped into
    # the canvas so whole-pixel rounding can never push the window
    # outside it.
    if crop_origins is not None:
        _sx = min(max(round(crop_origins[0][1]), 0), eff_width - width)
        _sy = min(max(round(crop_origins[0][2]), 0), eff_height - height)
        reproject += (
            f",sendcmd=f='{crop_command_file}',"
            f"crop@view={width}:{height}:{_sx}:{_sy}")

    # No sphere-rotation pass: the folded view yaw above already points the
    # framing at the direction of travel, and pitch works at yaw +-180 (71.3
    # vs 45.9 mean pixel diff at 180 vs 0), so the old two-pass reorientation
    # bought nothing but a full extra equirect render on every travel_yaw!=0
    # clip. Deleted, not moved.

    if dual:
        # The two fisheye tracks sit in the same container at the same size;
        # placing them side by side reproduces what v360's dfisheye input
        # expects.  Audio is taken from the first stream only.
        # The two fisheye streams are stacked in the order the stitcher expects:
        # rear lens first, front lens second (the profile's stack_order). With
        # the source order (0 then 1) the sphere comes out rotated 180 degrees,
        # so the direction of travel sits at yaw 180 and a reversed mount needs
        # travel_yaw=180 to bring it back. Swapping the inputs puts forward at
        # yaw 0 and the bicycle is visible when looking down. (Pitch works at
        # yaw +-180 -- re-measured 71.3 vs 45.9 -- so the swap is about framing,
        # not about escaping a degeneracy.)
        if use_blend:
            # Two-pass blend stitch: per-lens equirect on [s], then the
            # existing flat stage reads the sphere (input=equirect).
            stage_two = reproject.replace(f"input={proj}:", "input=equirect:")
            stage_two = stage_two.replace(f"id_fov={fov}", "id_fov=0")
            filtergraph = f"{sfg};[s]{stage_two}[v]"
        else:
            filtergraph = f"{STACK_ORDERS[order]}{reproject}[v]"
        args = ["ffmpeg", "-hide_banner", "-y"]
        # The seek bounds the SOURCE input. In blend mode the baked lens
        # tracks are already windowed (seeking them again seeks past EOF and
        # starves the graph); only the audio source takes -ss/-t (blend_seek).
        if start is not None and not use_blend:
            args += ["-ss", format_ts(snap_to_frame(start, source))]
        if duration is not None and not use_blend:
            args += ["-t", format_ts(duration)]
        if use_blend:
            # Baked lens tracks are ordinary video inputs [0:v]/[1:v]; the
            # mask is a looped still [2:v] pinned to the video rate (at the
            # 25 fps default the maskedmerge frame-sync churns). The source
            # rides along as [3] for audio only (the bakes carry no audio).
            # The source rides along sought and bounded like the video: an
            # unseeked full-file audio input outlives the video and the mux
            # never finishes.
            blend_seek = []
            if start is not None:
                blend_seek += ["-ss", format_ts(snap_to_frame(start, source))]
            if duration is not None:
                blend_seek += ["-t", format_ts(duration)]
            args += ["-i", str(lens_a), "-i", str(lens_b)]
            args += mask_input_args(mask_path,
                                    f"{source_fps(str(source)):g}")
            if tone is not None:
                # tone stills ride as [3:v]..[6:v] (looped, video rate);
                # the audio source shifts from [3] to [7]
                for tp in tone:
                    args += ["-loop", "1", "-framerate",
                             f"{source_fps(str(source)):g}", "-i", str(tp)]
                args += blend_seek + ["-i", str(source)]
                audio_idx = 7
            else:
                args += blend_seek + ["-i", str(source)]
                audio_idx = 3
        else:
            args += ["-i", str(source)]
        args += [
            "-filter_complex", filtergraph,
            "-map", "[v]",
        ]
        if include_audio:
            args += ["-map", f"{audio_idx}:a:0?" if use_blend else "0:a:0?"]
        else:
            args += ["-an"]
    else:
        filtergraph = reproject
        args = ["ffmpeg", "-hide_banner", "-y"]
        # The seek bounds the SOURCE input. In blend mode the baked lens
        # tracks are already windowed (seeking them again seeks past EOF and
        # starves the graph); only the audio source takes -ss/-t (blend_seek).
        if start is not None and not use_blend:
            args += ["-ss", format_ts(snap_to_frame(start, source))]
        if duration is not None:
            args += ["-t", format_ts(duration)]
        args += ["-i", str(source), "-vf", filtergraph]
        if not include_audio:
            args += ["-an"]

    # Output frame cap: graphs with infinite loop inputs (ramp mask) and
    # repeat-on-EOF joins (maskedmerge) do not terminate on their own -- a 3 s
    # window burned 200+ CPU-min with zero bytes out. Bound the output by
    # frame count whenever the duration is known (same lesson as the bake).
    if frames is not None:
        args += ["-frames:v", str(frames)]
    elif duration is not None:
        import math as _math
        try:
            _nframes = _math.ceil(duration * (source_fps(str(source)) or 29.97)) + 5
        except Exception:
            _nframes = None
        if _nframes is not None:
            args += ["-frames:v", str(_nframes)]
    args += [
        "-c:v", "libx264",
        "-preset", preset,
        "-crf", str(crf),
        "-pix_fmt", "yuv420p",
    ]
    if include_audio:
        args += [
        # Stereo is captured in the wearer's frame while the virtual camera
        # turns independently, so the audio is copied rather than rotated to
        # match a heading it never had.
        "-c:a", "aac",
        "-b:a", "192k",
        ]
    args += [
        str(output),
    ]

    if dry_run:
        command_file.unlink(missing_ok=True)
        if crop_command_file is not None:
            crop_command_file.unlink(missing_ok=True)
        return args

    try:
        subprocess.run(args, check=True)
    finally:
        command_file.unlink(missing_ok=True)
        if crop_command_file is not None:
            crop_command_file.unlink(missing_ok=True)
    return args


def _main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Reframe 360 footage along a camera path")
    parser.add_argument("source")
    parser.add_argument("output")
    parser.add_argument("--duration", type=float, default=None)
    parser.add_argument("--fov", type=float, default=100.0)
    parser.add_argument(
        "--sweep",
        type=float,
        default=None,
        metavar="DEGREES",
        help="demo path: yaw sweeps this far across the clip",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if args.sweep is not None:
        span = args.duration or 10.0
        path = [
            ControlPoint(t=0.0, yaw=-args.sweep / 2, fov=args.fov),
            ControlPoint(t=span, yaw=args.sweep / 2, fov=args.fov),
        ]
    else:
        path = [ControlPoint(t=0.0, fov=args.fov)]

    # Deliberately follows the delivered default (blend, no stitch
    # argument): this CLI renders a clip to keep/inspect, so it ships the
    # working seam by default like the main CLI (--stitch legacy there
    # opts out explicitly).
    command = render(
        args.source,
        args.output,
        path,
        duration=args.duration,
        dry_run=args.dry_run,
    )
    if args.dry_run:
        print(" ".join(command))


if __name__ == "__main__":
    _main()
