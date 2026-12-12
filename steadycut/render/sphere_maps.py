"""Analytic sphere maps: the one place sphere geometry is built.

Promoted from experiments/scratch/o5/select_source.py (Task 0.0): the old
geq-built blend mask wandered ~220 px off-meridian by row 256 (measured on
the cached mask), because it drew a radial ramp on a non-square fisheye
canvas while v360 maps iv_fov over the height. Everything here is pure
numpy on the equirect grid, both lenses, version-tagged cache keys.

Conventions (match the serving graph in stitch.sphere_filtergraph):
equirect x maps linearly to yaw, x=0 front; sphere weight wgt is 1.0 on
lens A's hemisphere. The mask PNG written from it is 255 at sphere front —
where the graph, whose B track carries yaw=180 and whose maskedmerge white
selects the second input, shows B. Both halves pinned in tests.

Track identity (measured, do not re-derive from prose): "A"/"B" below are
GRAPH roles, not hardware front/rear. Track 0:v:0 is served with yaw=0
(content centered x=1024) and calibrated by spec.lens_fov_a; track 0:v:1
with yaw=180 (centered x=0) by spec.lens_fov_b. The FOV fit assigns in the
same order (its A/B inputs are track 0/1), and lens_to_sphere(back=True)
maps track-1 pixels for the leveling frames. All three agree; only the
words "front"/"rear" are untrusted. Order-swap probe (185,183.5) vs
(183.5,185) scores 3.5/11.6 vs 4.0/11.0 — second-order either way.
"""
from __future__ import annotations

import numpy as np

C = 1440.0  # lens center px (2880 frame)
MASK_VERSION = "v2"

_MODEL_FOV_PAIR = None


def resolve_fov_pair(fov_a=None, fov_b=None):
    """(fov_a, fov_b) with any None side resolved to the model-nominal
    pair from the camera model profile (LensGeometry per-lens nominal
    FOVs -- the single source for the fallback pair). Callers that know
    a body's fitted or stored pair pass it explicitly; None means "no
    per-body pair", never a guess at one body's fit."""
    global _MODEL_FOV_PAIR
    if _MODEL_FOV_PAIR is None:
        from steadycut.ingest.cameras.insta360_x4 import PROFILE as _X4
        _MODEL_FOV_PAIR = _X4.lens.fov_pair()
    a, b = _MODEL_FOV_PAIR
    return (a if fov_a is None else float(fov_a),
            b if fov_b is None else float(fov_b))


def lens_geometry(w=2048, h=1024, fov_a=None, fov_b=None):
    """Per-pixel lens incidence + validity for both lenses.

    Returns dict with inc_a, inc_b (radians from each lens axis), valid_a,
    valid_b (inside the lens circle), and yaw (radians, 0 front).
    Pure equidistant model, centered, untilted — the mismatch budget is
    stated in test_fov_fit, not hidden here.
    """
    fov_a, fov_b = resolve_fov_pair(fov_a, fov_b)
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float64)
    az = (xs / w) * 2 * np.pi
    el = (0.5 - ys / h) * np.pi
    dx = np.cos(el) * np.sin(az)
    dy = np.sin(el)
    dz = np.cos(el) * np.cos(az)
    inc_a = np.arccos(np.clip(dz, -1, 1))
    inc_b = np.arccos(np.clip(-dz, -1, 1))
    fa = C / (np.radians(fov_a) / 2)
    fb = (C / (np.radians(fov_b) / 2))
    valid_a = (fa * inc_a) <= C
    valid_b = (fb * inc_b) <= C
    return {"inc_a": inc_a, "inc_b": inc_b, "valid_a": valid_a,
            "valid_b": valid_b, "yaw": np.arctan2(dx, dz)}


def seam_bias_px(seam_bias_deg: float, w: int) -> float:
    """Seam-bias azimuth in pano pixels at build width w."""
    return float(seam_bias_deg) * float(w) / 360.0


def seam_bias_limits_deg(fov_a: float, fov_b: float,
                         ramp_deg: float = 4.0) -> tuple[float, float]:
    """Coverage-safe seam-bias range (lo, hi) in degrees for a FOV pair.

    Positive bias moves both seams toward lens A's territory: A
    incidence at the seam falls to 90-bias, B rises to 90+bias
    (delivered frame). The ramp's far edge on the rising side must
    stay inside that lens's fitted FOV or the ramp blends pixels a
    lens does not have (validity snapping hardens the ramp edge into
    a cut), so hi = fov_b/2 - 90 - ramp_deg/2 and lo mirrors it with
    fov_a. An equal-FOV pair leaves only fov/2 - 90 - ramp/2 deg of
    headroom with a 4 deg ramp: the clean-fringe window is shut there
    (bias trades one lens's fringe for the other's), which is why stored
    equal-FOV profiles keep bias 0.
    """
    half_ramp = float(ramp_deg) / 2.0
    return (-(float(fov_a) / 2.0 - 90.0 - half_ramp),
            float(fov_b) / 2.0 - 90.0 - half_ramp)


def derive_seam_bias_deg(fov_a: float, fov_b: float, onset_a,
                         onset_b, ramp_deg: float = 4.0) -> float:
    """Per-body seam bias derived from measured rim-fringe onsets.

    Inputs are per-body profile measurements (rim_onset_a_deg /
    rim_onset_b_deg: delivered-frame incidence where each lens's rim
    colour fringe starts, e.g. rim blue excess past a threshold),
    the served FOV pair, and the ramp. No camera-specific numbers
    live here: a body with no onset measurement gets bias 0.

    Rule: centring the bias puts the clean window's centre at
    delta = (onset_b - onset_a)/2 (equal fringe margin both sides).
    The bias is only served when a clean window exists at all:
    A-side ramp-max incidence 90-delta+ramp_half must stay below
    onset_a and B-side 90+delta+ramp_half must stay below onset_b,
    intersected with the coverage-safe range of
    seam_bias_limits_deg. An empty window (equal-FOV bodies, where
    coverage leaves < ramp_half headroom) yields 0 -- no harm, the
    seams stay at the meridians. The sign flips automatically when
    onset_a > onset_b. A centre outside the window clamps to the
    nearest interior edge (small inset, so the ramp edge never sits
    exactly on an onset or a coverage edge).
    """
    if onset_a is None or onset_b is None:
        return 0.0
    try:
        fa, fb = float(fov_a), float(fov_b)
        oa, ob = float(onset_a), float(onset_b)
        ramp = float(ramp_deg)
    except (TypeError, ValueError):
        return 0.0
    if not (np.isfinite(fa) and np.isfinite(fb) and np.isfinite(oa)
            and np.isfinite(ob) and np.isfinite(ramp)):
        return 0.0
    # Incidence is an arccos range: an onset outside (0, 180] is not
    # a measurement (poisoned/mis-scaled profile data) and derives
    # 0 rather than a bias clamped to the coverage edge off garbage.
    # A physical onset past a lens's FOV edge (fringe never reached
    # in view) is inside this range and still clamps via coverage.
    if not (0.0 < oa <= 180.0 and 0.0 < ob <= 180.0):
        return 0.0
    half = ramp / 2.0
    lo = max(90.0 + half - oa, seam_bias_limits_deg(fa, fb, ramp)[0])
    hi = min(ob - 90.0 - half, seam_bias_limits_deg(fa, fb, ramp)[1])
    if hi <= lo:
        return 0.0
    centre = (ob - oa) / 2.0
    inset = min(0.25, (hi - lo) / 4.0)
    return float(min(max(centre, lo + inset), hi - inset))


def check_seam_bias(fov_a: float, fov_b: float, ramp_deg: float,
                    seam_bias_deg: float) -> None:
    """Refuse a seam bias outside the coverage-safe range, loudly.

    0.0 always passes (the uncorrected path). Any other value beyond
    seam_bias_limits_deg raises ValueError: serving a ramp whose far
    edge falls outside a lens's fitted FOV would silently harden
    into a cut plus smear.
    """
    if not seam_bias_deg:
        return
    lo, hi = seam_bias_limits_deg(fov_a, fov_b, ramp_deg)
    if seam_bias_deg < lo or seam_bias_deg > hi:
        raise ValueError(
            f"seam_bias_deg {seam_bias_deg:g} outside coverage-safe "
            f"range [{lo:g}, {hi:g}] for FOV {fov_a:g}/{fov_b:g} "
            f"ramp {ramp_deg:g}: ramp edge would leave a lens's "
            f"fitted coverage")


def offset_polylines(polylines: dict | None, seam_bias_deg: float,
                     w: int) -> dict | None:
    """Shift routed seam polylines by the seam bias at width w.

    Seam keys below the panorama midpoint move +bias_px, keys above
    move -bias_px: both seams move toward lens A's territory (A owns
    the delivered centre half), so A incidence at each seam falls by
    the bias and B incidence rises by it. Keys are the meridian
    columns (512/1536 at w=2048). Returns a new dict; the router's
    stored polylines are never mutated (the .npz stays unbiased, the
    offset applies at every mask consumer). Values wrap modulo w.
    """
    import numpy as np
    if polylines is None:
        return None
    if not seam_bias_deg:
        return dict(polylines)
    px = seam_bias_px(seam_bias_deg, w)
    out = {}
    for k, v in polylines.items():
        sgn = 1.0 if float(k) < w / 2.0 else -1.0
        out[k] = (np.asarray(v, dtype=float) + sgn * px) % float(w)
    return out


def _validity_forcing(wgt, g, fov_a, fov_b, incidence_cap_deg,
                      seam_bias_deg):
    """Apply the incidence cap + lens-validity forcing to a ramp.

    At bias 0 this is the historical analytic-frame forcing byte for
    byte. A nonzero bias moves the ramp into the band where the
    analytic frame's validity labels (FOVs swapped against the
    delivered tracks: analytic inc_a is delivered B incidence at
    fov_a) would hard-cut the ramp at the biased centre, so the
    biased path forces on delivered-frame validity instead: lens A
    (track 0, fov_a, axis at w/2) invalid shows B, lens B (track 1,
    fov_b, axis at 0) invalid shows A. Delivered incidences are the
    analytic pair swapped (lens_geometry inc_a == delivered inc_b).
    """
    import numpy as np
    cap = np.radians(incidence_cap_deg)
    better_a = g["inc_a"] <= g["inc_b"]
    wgt = np.where(np.minimum(g["inc_a"], g["inc_b"]) > cap,
                   better_a.astype(float), wgt)
    if seam_bias_deg:
        valid_a = g["inc_b"] <= np.radians(fov_a) / 2
        valid_b = g["inc_a"] <= np.radians(fov_b) / 2
        wgt = np.where(~valid_a, 1.0, wgt)
        wgt = np.where(~valid_b, 0.0, wgt)
        wgt = np.where(~valid_a & ~valid_b, 0.0, wgt)
        return wgt, valid_a | valid_b
    wgt = np.where(~g["valid_a"], 0.0, wgt)
    wgt = np.where(~g["valid_b"], 1.0, wgt)
    wgt = np.where(~g["valid_a"] & ~g["valid_b"], 0.0, wgt)
    return wgt, g["valid_a"] | g["valid_b"]


def blend_weight(w=2048, h=1024, ramp_deg=4.0, fov_a=None, fov_b=None,
                 incidence_cap_deg=100.0, seam_bias_deg=0.0):
    """Blend weight 0..1 (1 = lens A) + validity mask.

    Ramp of constant width in sphere yaw around both seam meridians
    (+-90 deg) — constant pixel width at every latitude, so the pole
    rows get a hard meridian switch instead of a full-row 0.5 smear. Above the
    incidence cap the better lens is hard-selected (no rim-vs-rim blend).
    Where a lens has no pixels the other wins outright (never blend black).

    seam_bias_deg moves both seam meridians toward lens A's
    territory (seam at w/4 +bias_px, seam at 3w/4 -bias_px in the
    delivered array frame, so delivered A incidence at the seam
    falls to 90-bias). 0.0 is the historical meridian ramp,
    byte-identical. A bias outside the coverage-safe range for the
    FOV pair raises (check_seam_bias).
    """
    fov_a, fov_b = resolve_fov_pair(fov_a, fov_b)
    check_seam_bias(fov_a, fov_b, ramp_deg, seam_bias_deg)
    g = lens_geometry(w, h, fov_a, fov_b)
    yaw = g["yaw"]
    half = np.radians(ramp_deg) / 2.0
    seam = np.pi / 2 + np.radians(seam_bias_deg)
    # signed distance to nearest seam: seams at +-seam; A owns
    # |yaw| < seam in the array frame (bias 0: |yaw| < pi/2).
    d = np.abs(np.abs(yaw) - seam)
    side = np.where(np.abs(yaw) < seam, 1.0, -1.0)
    # 0.5 at the seam, full ownership a half-width out.
    wgt = np.clip(0.5 + side * d / (2 * half), 0, 1)
    wgt = np.where(d >= half, (side + 1) / 2, wgt)
    wgt, valid = _validity_forcing(wgt, g, fov_a, fov_b,
                                   incidence_cap_deg, seam_bias_deg)
    return wgt.astype(np.float32), valid


def lens_to_sphere(fov, size=2880, w=2048, h=1024, back=False,
                   roll_b_deg=0.0, yaw_b_deg=0.0):
    """Sphere coords per lens pixel (inverse of build_maps).

    For each fisheye pixel: equidistant-inverse to ray, then equirectangular
    projection. Returns (sx, sy) float32 + valid (inside the lens circle).
    Lets sphere-space corrections (seam ramps) ride on lens tracks. C scales
    with the raster (angular geometry is size-independent); production lens
    frames are always 2880, matching build_maps' constant.

    roll_b_deg (lens B only, back=True): the fitted B clocking rotation
    about B's own optical axis that serving applies as v360 roll at
    yaw=180. Measured on ffmpeg 8.1.3 with a dot probe: at yaw=180,
    roll=+phi rotates the (dx, dy) ray components by R_z(+phi) in this
    function's ray coords (dz unchanged, so incidence and validity are
    untouched). Folding it here keeps lens-space transports (sphere
    delta, leveling) landing where the rolled serving projection puts
    them; without it they land off by up to roll*sin(incidence) --
    ~7.6 sphere px at corridor incidence for the fitted roll dose.

    yaw_b_deg (lens B only, back=True): fitted B yaw delta (deg) added
    to serving's v360 yaw=180. Measured on ffmpeg 8.1.3 with a dot
    probe: increasing the yaw parameter moves B content by -delta in
    azimuth (-5.69 px/deg at w=2048, the azimuth scale), elevation
    unchanged at roll=0. The fold rotates (dx, dz) so azimuth drops by
    delta (dy untouched), applied BEFORE the roll fold above --
    ffmpeg's default ypr composition (yaw, then roll), measured at
    large angles where the two orders differ by ~19 px; at the fitted
    doses they differ by <0.2 px. rorder must stay unset.
    """
    C = size / 2.0
    f = C / (np.radians(fov) / 2)
    ys, xs = np.mgrid[0:size, 0:size].astype(np.float64)
    ox, oy = xs - C, ys - C
    n = np.hypot(ox, oy)
    inc = n / f
    valid = n <= C
    s = np.sin(np.minimum(inc, np.pi)) / np.maximum(n, 1e-12)
    dx = np.where(back, -ox * s, ox * s)
    dy = -oy * s
    dz = np.where(back, -np.cos(np.minimum(inc, np.pi)),
                  np.cos(np.minimum(inc, np.pi)))
    if back and yaw_b_deg:
        d = np.radians(yaw_b_deg)
        cd, sd = np.cos(d), np.sin(d)
        dx, dz = dx * cd - dz * sd, dx * sd + dz * cd
    if back and roll_b_deg:
        phi = np.radians(roll_b_deg)
        cphi, sphi = np.cos(phi), np.sin(phi)
        dx, dy = dx * cphi - dy * sphi, dx * sphi + dy * cphi
    norm = np.sqrt(dx * dx + dy * dy + dz * dz) + 1e-12
    az = np.arctan2(dx / norm, dz / norm)
    el = np.arcsin(np.clip(dy / norm, -1, 1))
    sx = ((az / (2 * np.pi)) % 1.0 * w).astype(np.float32)
    sy = ((0.5 - el / np.pi) * h).astype(np.float32)
    return sx, sy, valid


def routed_weight(w=2048, h=1024, ramp_deg=4.0, fov_a=None, fov_b=None,
                  incidence_cap_deg=100.0, polylines=None, corridor_px=64,
                  seam_bias_deg=0.0):
    """Incidence weight gated by routed corridors (Task 3.2).

    Routing gates incidence, never replaces it: the ramp is recentered on
    each seam's polyline (same half-width), and OUTSIDE the corridor the
    better-hemisphere lens is hard-selected. Meridian polylines reproduce
    blend_weight byte-identically (pinned). polylines: {512: arr(1024,),
    1536: arr} in pano-x at width w, or None for both-meridian.

    seam_bias_deg offsets the polylines (offset_polylines) and, for
    the meridian case, the seam meridians themselves, all toward lens
    A's territory; the side boundary moves with the bias so the ramp
    stays monotone across the biased centre (at bias 0 every rule
    here is the historical one, byte-identical). Validity forcing
    follows _validity_forcing.
    """
    fov_a, fov_b = resolve_fov_pair(fov_a, fov_b)
    check_seam_bias(fov_a, fov_b, ramp_deg, seam_bias_deg)
    g = lens_geometry(w, h, fov_a, fov_b)
    yaw = g["yaw"]
    half = np.radians(ramp_deg) / 2.0
    seam = np.pi / 2 + np.radians(seam_bias_deg)
    yaw_px = ((yaw / (2 * np.pi)) % 1.0) * w  # 0..w, 0 = front
    side = np.where(np.abs(yaw) < seam, 1.0, -1.0)
    if polylines is None:
        # meridian distances in yaw radians: identical to blend_weight
        # (pinned byte-identical); pixel distances would need a 2π/w scale.
        d = np.minimum(np.abs(np.abs(yaw) - seam),
                       np.pi - np.abs(np.abs(yaw) - seam))
    else:
        polylines = offset_polylines(polylines, seam_bias_deg, w)
        d = np.full((h, w), np.inf)
        for s, arr in polylines.items():
            rows = np.clip((np.arange(h) * len(arr) // h), 0, len(arr) - 1)
            dd = np.abs(yaw_px - arr[rows][:, None])
            dd = np.minimum(dd, w - dd) * (2 * np.pi / w)
            d = np.minimum(d, dd)
    wgt = np.clip(0.5 + side * d / (2 * half), 0, 1)
    wgt = np.where(d >= half, (side + 1) / 2, wgt)
    wgt, valid = _validity_forcing(wgt, g, fov_a, fov_b,
                                   incidence_cap_deg, seam_bias_deg)
    return wgt.astype(np.float32), valid


def build_maps(w=2048, h=1024, fov_a=None, fov_b=None, feather_deg=3.0,
               roll_b_deg=0.0, yaw_b_deg=0.0):
    """Per-lens fisheye remap tables + incidence weight (lifts select_source).

    Returns (map_a, map_b, weight, inc_a, inc_b) with maps as (mx, my)
    float32 for cv2.remap. Kept for the FOV fit and scoring; the serving
    v360 graph uses blend_weight's mask, not these tables.

    roll_b_deg: inverse of lens_to_sphere's B roll fold -- the sphere ray
    is counter-rotated by R_z(-phi) before lens B coords are taken, so
    map_b samples the lens pixel whose rolled serving projection lands
    on this sphere pixel. Incidence/validity are roll-invariant.

    yaw_b_deg: inverse of lens_to_sphere's B yaw fold (forward order is
    yaw, then roll, so the inverse undoes roll first, then yaw: azimuth
    +delta). Yaw does NOT preserve incidence to the B axis, so map_b's
    radius uses the incidence of the yaw-undone ray, not inc_b of the
    target sphere pixel. Lens A is untouched at any yaw_b_deg.
    """
    fov_a, fov_b = resolve_fov_pair(fov_a, fov_b)
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float64)
    az = (xs / w) * 2 * np.pi
    el = (0.5 - ys / h) * np.pi
    dx = np.cos(el) * np.sin(az)
    dy = np.sin(el)
    dz = np.cos(el) * np.cos(az)
    inc_a = np.arccos(np.clip(dz, -1, 1))
    inc_b = np.arccos(np.clip(-dz, -1, 1))
    fa = C / (np.radians(fov_a) / 2)
    fb = (C / (np.radians(fov_b) / 2))
    out = {}
    for tag, inc, f in (("A", inc_a, fa), ("B", inc_b, fb)):
        if tag == "A":
            r = f * inc
            lx, ly = dx, -dy
        else:
            rx, ry = dx, dy
            if roll_b_deg:
                phi = np.radians(roll_b_deg)
                cphi, sphi = np.cos(phi), np.sin(phi)
                rx, ry = dx * cphi + dy * sphi, -dx * sphi + dy * cphi
            if yaw_b_deg:
                d = np.radians(yaw_b_deg)
                cd, sd = np.cos(d), np.sin(d)
                # Forward yaw drops azimuth by delta; inverse raises
                # it by delta on (dx, dz), leaving dy (post-roll) alone.
                rz = -rx * sd + dz * cd
                rx = rx * cd + dz * sd
                r = f * np.arccos(np.clip(-rz, -1, 1))
            else:
                r = f * inc
            lx, ly = -rx, -ry
        norm = np.hypot(lx, ly) + 1e-12
        mx = (C + r * lx / norm).astype(np.float32)
        my = (C + r * ly / norm).astype(np.float32)
        out[tag] = (mx, my, inc)
    gap = inc_b - inc_a
    fw = np.radians(feather_deg)
    wgt = np.clip(0.5 + gap / (2 * fw), 0, 1).astype(np.float32)
    return out["A"][:2], out["B"][:2], wgt, inc_a, inc_b


def full_globe_ok(fov_a, fov_b, ramp_deg=4.0):
    """Stabilization sweeps the view window anywhere on the globe, so full
    360 deg coverage is non-negotiable — even where the flat render never
    looks. Hard bar: fa+fb >= 360 (else true holes; inc_a+inc_b = 180 always,
    so holes open exactly below 360). Soft check: joint < ramp means the
    blend ramp eats past coverage into black (validity snapping hardens it
    into a cut plus smear — measured on an over-narrow fit trim). Returns
    (hard_ok, joint_deg). Equator binds; off-equator joint only widens."""
    joint = fov_a + fov_b - 360.0
    return joint >= 0.0, joint


def joint_valid_strip(seam_x, halfw, fov_a=None, fov_b=None, h=1024,
                      w=2048):
    """Joint-valid mask for a sphere-coordinate corridor strip, in V360
    OUTPUT frame (measured: track0/yaw0 centers output-1024, track1/yaw180
    centers output-0; lens_geometry's internal az=0 sits at output-1024, so
    its validity is 180 deg off here — this function does NOT reuse it).

    Analytic incidence vs half-FOV per lens, no black-pixel thresholds
    (scene confounds those). The overlap is only ~24 px wide at fitted
    FOVs — strips wider than that are mostly one-sided, and DIS matched
    against black edges there (measured blue-smear failure)."""
    fov_a, fov_b = resolve_fov_pair(fov_a, fov_b)
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float64)
    az = (xs / w) * 2 * np.pi
    el = (0.5 - ys / h) * np.pi
    dx = np.cos(el) * np.sin(az)
    dy = np.sin(el)
    dz = np.cos(el) * np.cos(az)
    # output-frame axes: track0 (fov_a) at az=pi (x=1024), track1 at az=0.
    inc_a = np.arccos(np.clip(-dz, -1, 1))
    inc_b = np.arccos(np.clip(dz, -1, 1))
    va = inc_a <= np.radians(fov_a) / 2
    vb = inc_b <= np.radians(fov_b) / 2
    x0 = max(0, seam_x - halfw)
    x1 = min(w, seam_x + halfw)
    return (va & vb)[:, x0:x1]
