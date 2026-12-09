"""Framing as a constrained path optimisation, per Tang/Wang/Liu (TOG 2018).

The scalar pitch this project has been chasing -- a per-recording constant, or a
slow correction to it -- cannot express the cases that keep going wrong: a
canopy gap with no boundary, a duck that puts the bike above the axis, a
head-reaction the sky bound cannot touch because it is one-sided. The 360
literature's answer is to stop solving for a scalar and solve for a PATH under
constraints, so that an infeasible case degrades to the minimum violation rather
than to nonsense.

The constraints here are the ones already measured on this footage, as look-at
targets rather than as objectives to chase:

  direction   the rider's own forward-motion direction (from the existing path)
  boundary    the ground/forest boundary at 0.48 of frame height
  bar         the bike's bar at 0.90, which with the measured 0.40 offset is
              the same statement about the same surface
  sky         at most 0.25 blue in the top band -- ONE-SIDED, and the reason is
              measured: a bound that can also push up satisfies a canopy gap by
              pointing the camera into the trees

The objective minimises total movement from the existing path, subject to those.
That ordering matters: with no active constraint the answer is exactly the
existing path, so this can only improve on it, and the unconstrained case is the
identity. A cue that turns out to be a per-recording constant (as the boundary
measurement now looks) contributes nothing rather than dragging the path.

Solved by projected gradient descent on a per-sample pitch sequence, with the
sky bound applied as a projection because it is genuinely one-sided, and the
composition targets as projections too -- a pitch that puts the boundary at 0.48
is reachable by rotation alone, and projecting onto it is exact rather than a
gradient step toward it.

Smoothing comes last and is a real term, not a tie-break: the head-reaction is
an uncorrected error source precisely because nothing penalises rapid rotation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable
import time as _time

import numpy as np

# Measured on this footage, not assumed.
TARGET_BOUNDARY = 0.48      # ground/forest line, fraction of frame height
BAR_OFFSET = 0.40           # bar sits this far below the boundary
V_FOV = 90.0                # of the delivered 4:3 frame
SKY_BOUND = 0.25            # blue allowed in the top 30% band
FLOOR, CEIL = -60.0, 60.0
TRUST_BAND = 0.12           # |measured - target| below this is already fine


@dataclass
class Constraints:
    """What the path must satisfy. Each may be None, meaning 'no opinion'."""

    base: np.ndarray                       # the existing path, per sample
    times: np.ndarray
    boundary: np.ndarray | None = None     # measured boundary fraction
    sky_share: Callable[[float], float] | None = None   # pitch -> share, or None
    bar_top: np.ndarray | None = None      # measured bar row fraction
    hold: np.ndarray | None = None         # True where nothing was measurable
    smooth_hz: float = 0.5                 # kernel length, if smoothing is asked
    smooth_w: float = 0.0                  # OFF by default: see below
    move_w: float = 1.0                    # weight on staying near the base
    comp_w: float = 2.0                    # weight on hitting the composition
    target: float = TARGET_BOUNDARY
    iters: int = 400
    lr: float = 0.35
    report: dict = field(default_factory=dict)


def _project_composition(pitch, measured, target, v_fov=V_FOV):
    """Put `measured` at `target` by rotating, when measured is finite.

    THE SIGN, carefully, because it was got wrong twice in review. Tilting the
    view DOWN raises the ground in frame, so the fraction where ground starts
    DECREASES. A boundary measured too LOW in frame (large fraction, too little
    ground showing) therefore needs a DOWNWARD pitch to reach a smaller target:

        out = pitch - (measured - target) * v_fov

    and the inverse, used by report(), is `implied = measured + delta / v_fov`.
    An earlier version of report() used a minus there and so reported every
    correction as making things worse, which sent the projection's sign the
    wrong way. The projection itself was right; the measurement of it was not.
    """
    out = np.array(pitch, dtype=float)
    m = np.isfinite(measured)
    if not m.any():
        return out
    dev = np.where(m, measured - target, 0.0)
    big = m & (np.abs(dev) > TRUST_BAND)
    out[big] = out[big] - dev[big] * v_fov
    return out


def _project_sky(pitch, share, bound=SKY_BOUND, floor=FLOOR, iters=24):
    """One-sided: tilt DOWN only, never up. The asymmetry is measured.

    A bound that CANNOT BE MET is declined, not enforced. Found on real footage:
    a share function reading ~0.93 against a 0.25 bound sent every sample to the
    floor, so the path came back constant -- the gyro path discarded, no
    stabilisation at all -- while the sky share still improved and every metric
    that counts improvement reported success.

    The check is therefore whether the bound is reachable AT ALL inside
    [floor, v]: if even the floor is over the bound, no downward pitch can satisfy
    it, and running the search to the floor anyway just destroys the framing
    without satisfying anything. Those samples are reported so a caller can see
    the bound was skipped rather than met.
    """
    if share is None:
        return (np.array(pitch, dtype=float), np.zeros(len(pitch), dtype=bool),
                np.zeros(len(pitch), dtype=bool))
    out = np.array(pitch, dtype=float)
    acted = np.zeros(len(pitch), dtype=bool)
    unreachable = np.zeros(len(pitch), dtype=bool)
    for i in range(len(out)):
        v = out[i]
        if share(v) <= bound:
            continue
        if share(floor) > bound:
            # no pitch in the reachable range satisfies this
            unreachable[i] = True
            continue
        lo, hi = floor, v
        for _ in range(iters):
            mid = 0.5 * (lo + hi)
            if share(mid) > bound:
                hi = mid
            else:
                lo = mid
        out[i] = 0.5 * (lo + hi)
        acted[i] = True
    return out, acted, unreachable


def solve(c: Constraints) -> np.ndarray:
    """Minimise movement + roughness subject to the constraints.

    The diagnostics (whether the bound was reachable, how many samples it was
    skipped on) are recorded on `c.report`, which `report()` reads. They are
    also on the Constraints object rather than returned, because a caller who
    re-constructs an identical Constraints to ask for the report would otherwise
    get an empty dict and conclude the bound was met. `report()` warns when it
    has no solve() diagnostics to read.

    Composition is an objective pull, not a projection: the observation view is
    rendered at a fixed orientation, so a measured boundary does not move when
    the delivered pitch does. Projecting it every iteration fought the other
    terms and converged to a compromise satisfying none of them.

    The sky bound IS a projection, because it is one-sided by measurement rather
    than by preference, and enforcing it as a soft term would let a sample drift
    above the bound and stay there.

    Smoothing is OFF unless asked for (`smooth_w=0`). It was on by default, and
    that broke the one property the formulation rests on: with no active
    constraint the answer must be the input path exactly, so that the optimiser
    can only ever improve on it. A default term that moves the path when nothing
    is wrong is a term that has to be switched off to be trusted.

    Order within an iteration: pull toward the measured composition, then toward
    the base path where nothing was measured, then toward the smoothed self if
    smoothing was asked for, then enforce the bound.
    """
    p = np.array(c.base, dtype=float)
    n = len(p)
    if n == 0:
        return p
    dt = float(np.median(np.diff(c.times))) if n > 1 else 1.0
    smoothness = None
    if c.smooth_hz > 0 and n > 2:
        tau = 1.0 / (2.0 * np.pi * c.smooth_hz)
        # A length-1 box filter is the IDENTITY, and round(tau/dt) is 1 for any
        # smooth_hz below ~1 Hz at 4 Hz sampling -- so the first version of this
        # term computed a kernel of one sample and smoothed nothing, which is why
        # the head-reaction test could not fail. A single-sample spike needs a
        # window spanning several samples to be attenuated at all.
        k = max(3, int(round(tau / dt)))
        k = min(k, n if n % 2 else n - 1)
        if k >= 3:
            ker = np.ones(k) / k
            pad = k // 2
            xp = np.pad(p, pad, mode="edge")
            smoothed = np.convolve(xp, ker, mode="valid")[:n]
            if np.size(smoothed) == n:
                smoothness = smoothed

    # The observation view is rendered at a FIXED orientation, so a measured
    # boundary does not move when the delivered pitch changes: it is a property
    # of the scene, not of the framing. That makes the composition term an
    # OBJECTIVE (a pull toward the target), not a projection (a hard set).
    # Projecting it every iteration fought the other two terms and converged to
    # a compromise satisfying none of them; the two earlier attempts made that
    # mistake in opposite directions.
    #
    # So: accumulate a desired pitch from whatever is measurable, pull toward it
    # with a weight, pull toward the base path, pull toward its own smoothed
    # self, and enforce the sky bound as the one hard projection -- which it
    # genuinely is, because it is one-sided by measurement, not by preference.
    desired = np.array(c.base, dtype=float)
    weight = np.zeros(n)
    if c.boundary is not None:
        m = np.isfinite(c.boundary)
        if c.hold is not None:
            m &= ~c.hold            # hold: do not guess a row
        if m.any():
            desired[m] = _project_composition(c.base[m], c.boundary[m], c.target)
            weight[m] = 1.0
    if c.bar_top is not None:
        bm = np.isfinite(c.bar_top)
        if bm.any():
            b_target = c.target - BAR_OFFSET
            want = _project_composition(c.base[bm], c.bar_top[bm], b_target)
            if weight[bm].any():
                # two statements of one surface: average them rather than let the
                # second overwrite the first
                desired[bm] = (desired[bm] + want) / 2.0
            else:
                desired[bm] = want
                weight[bm] = 1.0

    # Where something was MEASURED, the measurement is the answer and the base
    # path is not consulted at all. Where nothing was measured, the base path IS
    # the answer. Letting move_w pull toward base where a measurement exists made
    # the solve settle at 2/3 of the needed correction, because the two terms
    # balanced rather than one deferring to the other.
    seen = weight > 0
    if c.smooth_w <= 0.0:
        smoothness = None
    unreachable_total = 0
    for _ in range(c.iters):
        p = p - c.lr * c.comp_w * weight * (p - desired)
        if (~seen).any():
            p = p - c.lr * c.move_w * (~seen) * (p - c.base)
        if smoothness is not None:
            p = p - c.lr * c.smooth_w * (p - smoothness)
        p, _, unreach = _project_sky(p, c.sky_share)
        unreachable_total = max(unreachable_total, int(unreach.sum()))
        p = np.clip(p, FLOOR, CEIL)
    c.report["unsatisfiable_samples"] = unreachable_total
    c.report["bound_satisfied"] = unreachable_total == 0
    return p


def report(c: Constraints, solved: np.ndarray) -> dict:
    """What moved, and how much each constraint was binding."""
    base = np.asarray(c.base, dtype=float)
    out = dict(c.report) if c.report else {}
    if not c.report:
        # A report built from a Constraints that solve() never saw carries no
        # diagnostics, and a caller reading an absent key would conclude the
        # bound was met. Say so rather than let it pass.
        out["solved"] = False
    out.update({
        "samples": int(len(solved)),
        "moved_samples": int(np.sum(np.abs(solved - base) > 0.05)),
        "max_shift": float(np.max(np.abs(solved - base))) if len(solved) else 0.0,
        "rms_shift": float(np.sqrt(np.mean((solved - base) ** 2)))
        if len(solved) else 0.0,
    })
    if len(solved) > 2:
        r_base = np.abs(np.diff(base)).mean()
        r_solved = np.abs(np.diff(solved)).mean()
        out["mean_step_before"] = float(r_base)
        out["mean_step_after"] = float(r_solved)
    if c.boundary is not None:
        m = np.isfinite(c.boundary) & ~np.asarray(c.hold, dtype=bool)
        if m.any():
            out["boundary_error_before"] = float(
                np.nanmean(np.abs(c.boundary[m] - c.target)))
            # inverse of the projection: a delta of -dev*v_fov moves the implied
            # boundary by -dev, so implied = measured + delta/v_fov
            after = c.boundary[m] + (solved[m] - base[m]) / V_FOV
            out["boundary_error_after"] = float(np.nanmean(np.abs(after - c.target)))
    if c.sky_share is not None:
        sb = np.array([c.sky_share(v) for v in base])
        sa = np.array([c.sky_share(v) for v in solved])
        out["frames_over_sky_bound_before"] = int(np.sum(sb > SKY_BOUND))
        out["frames_over_sky_bound_after"] = int(np.sum(sa > SKY_BOUND))
    return out


# --------------------------------------------------------------- wander mode
"""Wander (bell-potential) framing: a SECOND mode of this solver.

Pitch mode above is unchanged: ``solve`` minimises deviation from
``c.base`` and with no active constraint returns the input path exactly.

Wander mode is a different invariant (plan arch-5): the subject has no
target point.  The aim is a free path whose VELOCITY is the movement
term -- there is no base path to relax toward (relaxing toward the
travel path inside the flat band would drag the aim with the camera,
which is the opposite of letting the subject roam).  Per accepted
sample the subject sits at frame fraction ``u`` (horizontal) and
``v`` (vertical) under the current aim, and the potential is

    V(u) = ((max(0, |u-0.5| - 0.25)) / sigma) ** 2,   sigma = 1/6

i.e. ZERO pull inside the middle half (|u-0.5| < 0.25: free wander,
hold-last-aim) and quadratic tails outside it.  Sigma is a DESIGN
CONSTANT (the 1/3 and 2/3 lines sit at +-1 sigma), never tuned to a
clip; it is not a parameter of the solve.  Vertical uses the same form
scaled by ``vertical_weight`` (proposed 0.5, owner taste).

Stay-in-frame is a HARD constraint (projection after every step) and
overrides slew: slew is a SOFT quadratic penalty on aim speed above
the limit plus a small penalty on any aim velocity, and the achieved
maximum slew is REPORTED, never a fail on its own -- a slew
exceedance that keeps the subject in frame is correct behaviour.

Lost samples break the aim into independent segments (T3 semantics):
no potential, velocity or roughness term couples across a lost gap,
lost samples carry no aim (NaN), and the result exposes per-segment
anchors only -- there is deliberately no flat anchor list a consumer
could interpolate across a gap.  Yaw is unwrapped per segment.

Solved per segment by Adam on the mean objective (potential +
movement + roughness) with the hard projection applied each
iteration, initialised at the segment's first accepted subject
direction HELD CONSTANT.  The initialisation is part of the
semantics, stated plainly: with the subject inside the flat band the
objective's optimum is a manifold (any aim path keeping the subject
in the band while moving at the subject's velocity scores the same),
and a solver started at aim=subject stays there -- slavish centring,
the exact behaviour wander mode exists to avoid (measured: started
at the subject, every scenario below kept u=0.5 exactly).  Starting
from the held first direction, the potential gradient only moves
the aim when the subject leaves the band, which is the
hold-last-aim-inside-the-band invariant.
"""

# DESIGN CONSTANTS (arch-5): not per-clip parameters, do not tune.
WANDER_SIGMA_FRAC = 1.0 / 6.0        # frame width; 1/3, 2/3 at +-1 sigma
WANDER_FLAT_HALF_FRAC = 0.25         # middle half: |u-0.5| < 0.25 is free
# PROPOSED defaults -- owner taste at the T4 eye-check, labelled as such.
WANDER_DEFAULT_SLEW_DEG_S = 10.0     # soft aim-speed limit, deg/s
WANDER_DEFAULT_VERTICAL_WEIGHT = 0.5
WANDER_DEFAULT_HARD_MARGIN_FRAC = 0.05
# Temperature of the IMPLIED occupancy p ~ exp(-V/T) the metrics compare
# against.  T=1 is the pre-registered reading of arch-5's flat-top-plus-
# quadratic-tails target; the histogram distance is reported, and the
# binding gates are the hard violations and the wall bound (below).
WANDER_IMPLIED_TEMPERATURE = 1.0


def bell_potential(u):
    """Flattened quadratic bell potential V(u) (see module section)."""
    u = np.asarray(u, dtype=float)
    excess = np.maximum(0.0, np.abs(u - 0.5) - WANDER_FLAT_HALF_FRAC)
    return (excess / WANDER_SIGMA_FRAC) ** 2


def _yaw_pitch_dirs(yaw_deg, pitch_deg):
    y, p = np.radians(np.asarray(yaw_deg, float)), np.radians(np.asarray(pitch_deg, float))
    cp = np.cos(p)
    return np.stack([cp * np.sin(y), np.sin(p), cp * np.cos(y)], axis=-1)


def _centre_basis(centre_dirs):
    """(right, up, forward) per centre direction; same convention as
    `subject_coords._centre_basis` (the frame fractions below are the
    rectilinear pixel of `body_dir_to_rectilinear_pixel` at roll 0,
    normalised to [0, 1] across the delivered frame)."""
    z = np.asarray(centre_dirs, float)
    up_ref = np.where(np.abs(z[..., 1:2]) < 0.9,
                      np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0]))
    x = np.cross(up_ref, z)
    x = x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-300)
    y = np.cross(z, x)
    return x, y, z


def _fractions_from_dirs(subj_dirs, aim_dirs, h_fov_deg, aspect_w_h):
    """Subject frame fractions (u, v) and tangent coords under an aim.

    u = 0.5 + 0.5 * (s.r / s.c) / tan(h_fov/2)         (0 left, 1 right)
    v = 0.5 - 0.5 * (s.u / s.c) / tan(v_fov/2)         (0 top, 1 bottom)
    with v_fov derived from h_fov at the delivered aspect
    (v_fov = 2*atan(tan(h_fov/2) / aspect)).  Directions at/behind the
    aim plane (s.c <= 0) keep their tangent sign with a floored
    denominator so the potential stays finite and directional; such a
    subject is outside the frame by any reading.
    """
    r, up, c = _centre_basis(aim_dirs)
    a = np.einsum("...i,...i->...", subj_dirs, r)
    b = np.einsum("...i,...i->...", subj_dirs, up)
    d = np.einsum("...i,...i->...", subj_dirs, c)
    dsafe = np.where(d > 1e-9, d, 1e-9)
    tx, ty = a / dsafe, b / dsafe
    tan_h = np.tan(np.radians(h_fov_deg) / 2.0)
    tan_v = tan_h / float(aspect_w_h)
    return 0.5 + 0.5 * tx / tan_h, 0.5 - 0.5 * ty / tan_v, tx, ty, d


def wander_fractions(subject_yaw_deg, subject_pitch_deg,
                     aim_yaw_deg, aim_pitch_deg, h_fov_deg, aspect_w_h=4.0 / 3.0):
    """Subject (u, v) frame fractions under an aim, yaw/pitch in deg.

    Yaw values may be wrapped or unwrapped: only directions enter.
    Returns (u, v) arrays broadcast over the inputs.
    """
    s = _yaw_pitch_dirs(subject_yaw_deg, subject_pitch_deg)
    a = _yaw_pitch_dirs(aim_yaw_deg, aim_pitch_deg)
    u, v, _tx, _ty, _d = _fractions_from_dirs(s, a, h_fov_deg, aspect_w_h)
    return u, v


def _dirs_to_yaw_pitch_unwrapped(dirs, yaw_ref_deg):
    z = np.asarray(dirs, float)
    yaw = np.degrees(np.arctan2(z[..., 0], z[..., 2]))
    pitch = np.degrees(np.arcsin(np.clip(z[..., 1], -1.0, 1.0)))
    ref = np.asarray(yaw_ref_deg, float)
    yaw = ref + ((yaw - ref + 180.0) % 360.0 - 180.0)
    return yaw, pitch


@dataclass
class WanderConstraints:
    """Inputs for `solve_wander`.  `accepted` is False on lost samples
    (their subject angles are ignored placeholders, T3 v1 semantics).

    `h_fov_deg`/`aspect_w_h` name the DELIVERED frame the fractions
    are measured in (production default h_fov 100 at 4:3 unless the
    caller's path says otherwise -- pass the path's own fov).
    """

    times: np.ndarray
    subject_yaw_deg: np.ndarray
    subject_pitch_deg: np.ndarray
    accepted: np.ndarray
    h_fov_deg: float = 100.0
    aspect_w_h: float = 4.0 / 3.0
    slew_deg_s: float = WANDER_DEFAULT_SLEW_DEG_S          # PROPOSED
    vertical_weight: float = WANDER_DEFAULT_VERTICAL_WEIGHT  # PROPOSED
    hard_margin_frac: float = WANDER_DEFAULT_HARD_MARGIN_FRAC  # PROPOSED
    move_w: float = 0.05     # any aim velocity (hold still in the band)
    slew_w: float = 5.0      # aim speed above `slew_deg_s` (SOFT)
    rough_w: float = 0.5     # aim acceleration (no fast reversals, R13)
    iters: int = 400
    step_deg: float = 0.25


@dataclass
class WanderResult:
    """Per-sample wander aim aligned with the input samples.

    Aim/subject/fractions are NaN where the sample is lost (no aim
    exists across a gap); `segment_id` is -1 there and otherwise the
    index of the accepted run the sample belongs to.  Subject yaw is
    unwrapped per segment.
    """

    times: np.ndarray
    aim_yaw_deg: np.ndarray
    aim_pitch_deg: np.ndarray
    subject_yaw_deg: np.ndarray
    subject_pitch_deg: np.ndarray
    accepted: np.ndarray
    segment_id: np.ndarray
    u_frac: np.ndarray
    v_frac: np.ndarray
    h_fov_deg: float
    aspect_w_h: float
    slew_deg_s: float
    hard_margin_frac: float
    wall_s: float = 0.0
    report: dict = field(default_factory=dict)

    def segments(self):
        """Per-segment aim anchors [(t, yaw_deg, pitch_deg), ...].

        Times stay on the input sample clock (a consumer holding a
        clip-relative clock subtracts its clip start, exactly as
        `track_to_aim_anchors` consumers do).  There is no flat
        anchor accessor: interpolating across a lost gap would
        present the two sides as one lock.
        """
        out = []
        for sid in sorted(set(int(s) for s in self.segment_id if s >= 0)):
            m = self.segment_id == sid
            out.append([(float(t), float(y), float(p)) for t, y, p in
                        zip(self.times[m], self.aim_yaw_deg[m],
                            self.aim_pitch_deg[m])])
        return out


def _validate_wander(c: WanderConstraints):
    t = np.asarray(c.times, float)
    sy = np.asarray(c.subject_yaw_deg, float)
    sp = np.asarray(c.subject_pitch_deg, float)
    acc = np.asarray(c.accepted, bool)
    if not (len(t) == len(sy) == len(sp) == len(acc)):
        raise ValueError("wander inputs must have equal lengths")
    if len(t) and not np.all(np.diff(t) > 0):
        raise ValueError("wander times must be strictly increasing")
    if acc.any() and not (np.all(np.isfinite(sy[acc]))
                          and np.all(np.isfinite(sp[acc]))):
        raise ValueError("accepted subject angles must be finite")
    if not np.all(np.isfinite(t)):
        raise ValueError("wander times must be finite")
    if not (0.0 < float(c.h_fov_deg) < 180.0):
        raise ValueError(f"h_fov_deg must be in (0, 180): {c.h_fov_deg}")
    if not float(c.aspect_w_h) > 0:
        raise ValueError(f"aspect_w_h must be positive: {c.aspect_w_h}")
    if not float(c.slew_deg_s) > 0:
        raise ValueError(f"slew_deg_s must be positive: {c.slew_deg_s}")
    if not float(c.vertical_weight) >= 0:
        raise ValueError("vertical_weight must be >= 0")
    if not 0.0 <= float(c.hard_margin_frac) < 0.5:
        raise ValueError("hard_margin_frac must be in [0, 0.5)")
    for name in ("move_w", "slew_w", "rough_w"):
        if not float(getattr(c, name)) >= 0:
            raise ValueError(f"{name} must be >= 0")
    if int(c.iters) < 0 or not float(c.step_deg) > 0:
        raise ValueError("iters must be >= 0 and step_deg > 0")
    return t, sy, sp, acc


def _segments_of(acc):
    segs, start = [], None
    for i, a in enumerate(acc):
        if a and start is None:
            start = i
        elif not a and start is not None:
            segs.append((start, i))
            start = None
    if start is not None:
        segs.append((start, len(acc)))
    return segs


def _project_hard(s_dirs, yaw, pitch, c: WanderConstraints):
    """Rotate the aim until the subject is inside the hard bounds.

    Exact in tangent coordinates: rotating the centre by alpha about
    the up axis towards the subject sends tx -> tan(atan(tx)-alpha),
    so alpha = atan(tx) - atan(tx_wanted) puts the subject on the
    bound; likewise about the right axis for ty.  Horizontal then
    vertical, two passes (the rotations do not quite commute).
    """
    lo = float(c.hard_margin_frac)
    hi = 1.0 - lo
    tan_h = np.tan(np.radians(c.h_fov_deg) / 2.0)
    tan_v = tan_h / float(c.aspect_w_h)
    for _ in range(2):
        aim_dirs = _yaw_pitch_dirs(yaw, pitch)
        r, up, cen = _centre_basis(aim_dirs)
        a = np.einsum("ni,ni->n", s_dirs, r)
        b = np.einsum("ni,ni->n", s_dirs, up)
        d = np.einsum("ni,ni->n", s_dirs, cen)
        tx = np.where(d > 1e-9, a / np.where(d > 1e-9, d, 1.0), np.sign(a) * 1e9)
        ty = np.where(d > 1e-9, b / np.where(d > 1e-9, d, 1.0), np.sign(b) * 1e9)
        want_x = np.clip(tx, (2 * lo - 1) * tan_h, (2 * hi - 1) * tan_h)
        alpha = np.arctan(tx) - np.arctan(want_x)
        cen2 = np.cos(alpha)[:, None] * cen + np.sin(alpha)[:, None] * r
        # refresh the up axis on the moved centre for the vertical leg
        _r2, up2, _ = _centre_basis(cen2)
        b2 = np.einsum("ni,ni->n", s_dirs, up2)
        d2 = np.einsum("ni,ni->n", s_dirs, cen2)
        ty2 = np.where(d2 > 1e-9, b2 / np.where(d2 > 1e-9, d2, 1.0),
                       np.sign(b2) * 1e9)
        # v in [lo, hi]  <=>  ty in [(1-2hi)*tan_v, (1-2lo)*tan_v]
        want_y = np.clip(ty2, (1 - 2 * hi) * tan_v, (1 - 2 * lo) * tan_v)
        beta = np.arctan(ty2) - np.arctan(want_y)
        cen3 = np.cos(beta)[:, None] * cen2 + np.sin(beta)[:, None] * up2
        cen3 = cen3 / np.maximum(np.linalg.norm(cen3, axis=-1, keepdims=True), 1e-300)
        yaw, pitch = _dirs_to_yaw_pitch_unwrapped(cen3, yaw)
        pitch = np.clip(pitch, -89.0, 89.0)
    return yaw, pitch


def _solve_segment(ts, syaw, spitch, c: WanderConstraints):
    s_dirs = _yaw_pitch_dirs(syaw, spitch)
    n = len(ts)
    # Held-constant init: see the section docstring (the tie-break).
    yaw = np.full(n, float(syaw[0])) if n else np.array([], float)
    pitch = np.full(n, float(spitch[0])) if n else np.array([], float)
    if n == 0:
        return yaw, pitch
    dt = np.diff(ts) if n > 1 else np.array([])
    slew = float(c.slew_deg_s)
    vw = float(c.vertical_weight)

    def gradient(Y, P):
        """Per-coordinate gradient of the mean objective.

        The potential term separates per sample (u_i, v_i depend only
        on aim_i), so its gradient comes from evaluating u/v at
        Y+-h / P+-h for the WHOLE array at once and reading element i
        -- each element saw only its own perturbation.  (Differencing
        the scalar mean objective under a whole-array perturbation
        would give only the directional derivative along (1,...,1),
        which cancels exactly on a symmetric oscillation.)  The
        movement/slew/roughness penalties are quadratic/hinge
        functions of the step and second-difference operators; their
        gradients are the adjoints of those operators, derived
        inline.  Angular steps use a = dY*cos(P_i), b = dP.
        """
        S = s_dirs

        def pot_terms(Yv, Pv):
            u, v, *_ = _fractions_from_dirs(
                S, _yaw_pitch_dirs(Yv, Pv), c.h_fov_deg, c.aspect_w_h)
            return bell_potential(u) + vw * bell_potential(v)

        h = 0.01  # deg
        gY = (pot_terms(Y + h, P) - pot_terms(Y - h, P)) / (2 * h) / n
        gP = (pot_terms(Y, P + h) - pot_terms(Y, P - h)) / (2 * h) / n
        if n < 2:
            return gY, gP
        deg2rad = np.pi / 180.0
        cosP = np.cos(np.radians(P))
        sinP = np.sin(np.radians(P))
        dY = np.diff(Y)
        dP = np.diff(P)
        a = dY * cosP[:-1]
        b = dP
        qa, qb = a / dt, b / dt
        speed = np.sqrt(qa ** 2 + qb ** 2)
        ns = len(dt)
        # d(penalty)/d(qa), d/d(qb) from movement + soft slew hinge
        wa_q = c.move_w * 2.0 * qa / slew ** 2
        wb_q = c.move_w * 2.0 * qb / slew ** 2
        over = speed > slew
        if np.any(over):
            coef = np.where(over,
                            c.slew_w * 2.0 * (speed / slew - 1.0) / slew
                            / np.maximum(speed, 1e-300), 0.0)
            wa_q = wa_q + coef * qa
            wb_q = wb_q + coef * qb
        wa = wa_q / ns / dt      # wrt a_i
        wb = wb_q / ns / dt      # wrt b_i
        gY[:-1] -= wa * cosP[:-1]
        gY[1:] += wa * cosP[:-1]
        # a_i depends on P_i through cos(P_i); b_i = P_{i+1} - P_i
        gP[:-1] += wa * (-dY * sinP[:-1]) * deg2rad - wb
        gP[1:] += wb
        if n > 2:
            dtm = float(np.mean(dt))
            scale = slew * dtm
            ddY = Y[2:] - 2 * Y[1:-1] + Y[:-2]
            ddP = P[2:] - 2 * P[1:-1] + P[:-2]
            cc = ddY * cosP[1:-1]
            nr = len(ddP)
            wc = c.rough_w * 2.0 * cc / scale ** 2 / nr   # wrt c_j
            we = c.rough_w * 2.0 * ddP / scale ** 2 / nr  # wrt e_j
            gY[:-2] += wc * cosP[1:-1]
            gY[1:-1] -= 2.0 * wc * cosP[1:-1]
            gY[2:] += wc * cosP[1:-1]
            gP[1:-1] += wc * (-ddY * sinP[1:-1]) * deg2rad
            gP[:-2] += we
            gP[1:-1] -= 2.0 * we
            gP[2:] += we
        return gY, gP

    mY = np.zeros(n)
    mP = np.zeros(n)
    vY = np.zeros(n)
    vP = np.zeros(n)
    b1, b2, eps = 0.9, 0.999, 1e-8
    for it in range(int(c.iters)):
        gY, gP = gradient(yaw, pitch)
        mY = b1 * mY + (1 - b1) * gY
        mP = b1 * mP + (1 - b1) * gP
        vY = b2 * vY + (1 - b2) * gY ** 2
        vP = b2 * vP + (1 - b2) * gP ** 2
        bc1 = 1 - b1 ** (it + 1)
        bc2 = 1 - b2 ** (it + 1)
        lr = float(c.step_deg) * (1.0 - 0.9 * it / max(1, int(c.iters)))
        yaw = yaw - lr * (mY / bc1) / (np.sqrt(vY / bc2) + eps)
        pitch = pitch - lr * (mP / bc1) / (np.sqrt(vP / bc2) + eps)
        pitch = np.clip(pitch, -89.0, 89.0)
        yaw, pitch = _project_hard(s_dirs, yaw, pitch, c)
    return yaw, pitch


def solve_wander(c: WanderConstraints) -> WanderResult:
    """Bell-potential wander aim for one subject track's samples.

    See the wander-mode section docstring for the invariant.  Pitch
    mode (`solve`) is untouched by everything here.
    """
    t0 = _time.perf_counter()
    times, sy, sp, acc = _validate_wander(c)
    n = len(times)
    aim_yaw = np.full(n, np.nan)
    aim_pitch = np.full(n, np.nan)
    subj_yaw_u = np.full(n, np.nan)
    subj_pitch = np.full(n, np.nan)
    seg_id = np.full(n, -1, dtype=int)
    for sid, (i0, i1) in enumerate(_segments_of(acc)):
        y = np.degrees(np.unwrap(np.radians(sy[i0:i1])))
        p = np.array(sp[i0:i1], float)
        ay, ap = _solve_segment(times[i0:i1], y, p, c)
        aim_yaw[i0:i1] = ay
        aim_pitch[i0:i1] = ap
        subj_yaw_u[i0:i1] = y
        subj_pitch[i0:i1] = p
        seg_id[i0:i1] = sid
    with np.errstate(invalid="ignore"):
        u, v = wander_fractions(subj_yaw_u, subj_pitch, aim_yaw, aim_pitch,
                                c.h_fov_deg, c.aspect_w_h)
    u = np.where(acc, u, np.nan)
    v = np.where(acc, v, np.nan)
    res = WanderResult(
        times=times, aim_yaw_deg=aim_yaw, aim_pitch_deg=aim_pitch,
        subject_yaw_deg=subj_yaw_u, subject_pitch_deg=subj_pitch,
        accepted=acc, segment_id=seg_id, u_frac=u, v_frac=v,
        h_fov_deg=float(c.h_fov_deg), aspect_w_h=float(c.aspect_w_h),
        slew_deg_s=float(c.slew_deg_s),
        hard_margin_frac=float(c.hard_margin_frac),
        wall_s=_time.perf_counter() - t0)
    # One metrics pass, after wall_s is final (its controller_wall
    # fields describe the solve, not the metric arithmetic).
    res.report = wander_metrics(res)
    return res


def solve_wander_from_samples(samples, start=0.0, **kw) -> WanderResult:
    """T3 v1 samples (objects with t/yaw_deg/pitch_deg/lost) -> wander aim.

    Times are shifted by `start` (the clip start on the media clock),
    matching `track_to_aim_anchors`; lost samples break segments.
    Extra keywords are `WanderConstraints` fields.
    """
    samples = list(samples)
    c = WanderConstraints(
        times=np.array([float(s.t) - float(start) for s in samples]),
        subject_yaw_deg=np.array([float(s.yaw_deg) for s in samples]),
        subject_pitch_deg=np.array([float(s.pitch_deg) for s in samples]),
        accepted=np.array([not s.lost for s in samples], dtype=bool),
        **kw)
    return solve_wander(c)


def implied_occupancy(bins=10):
    """Bin probabilities of the occupancy the bell potential IMPLIES,
    p(u) ~ exp(-V(u)/T) at bin centres (flat top, quadratic tails)."""
    edges = np.linspace(0.0, 1.0, int(bins) + 1)
    centres = 0.5 * (edges[:-1] + edges[1:])
    w = np.exp(-bell_potential(centres) / WANDER_IMPLIED_TEMPERATURE)
    return edges, w / w.sum()


def occupancy_against_implied(u):
    """Observed u occupancy vs the implied target (arch-5 metrics).

    Outer-10% dwell is u < 0.10 (left) / u > 0.90 (right); middle half
    is 0.25 <= u <= 0.75.  Non-finite entries are dropped.
    """
    u = np.asarray(u, float)
    u = u[np.isfinite(u)]
    edges, implied = implied_occupancy()
    if len(u) == 0:
        return {"n": 0, "histogram": [0.0] * 10, "implied": implied.tolist(),
                "l1_vs_implied": None, "middle_half_fraction": None,
                "outer10_left_fraction": None, "outer10_right_fraction": None}
    hist, _ = np.histogram(np.clip(u, 0.0, 1.0), bins=edges)
    hist = hist / hist.sum()
    return {
        "n": int(len(u)),
        "histogram": hist.tolist(),
        "implied": implied.tolist(),
        "l1_vs_implied": float(np.sum(np.abs(hist - implied))),
        "middle_half_fraction": float(np.mean((u >= 0.25) & (u <= 0.75))),
        "outer10_left_fraction": float(np.mean(u < 0.10)),
        "outer10_right_fraction": float(np.mean(u > 0.90)),
    }


def _slew_stats(times, yaw, pitch, seg_id, slew_limit):
    speeds = []
    for sid in sorted(set(int(s) for s in seg_id if s >= 0)):
        m = seg_id == sid
        if m.sum() < 2:
            continue
        t, y, p = times[m], yaw[m], pitch[m]
        dt = np.diff(t)
        dy = np.diff(y) * np.cos(np.radians(p[:-1]))
        dp = np.diff(p)
        speeds.append(np.sqrt((dy / dt) ** 2 + (dp / dt) ** 2))
    if not speeds:
        return {"max_slew_deg_s": 0.0, "p95_slew_deg_s": 0.0,
                "frac_over_slew": 0.0}
    s = np.concatenate(speeds)
    return {"max_slew_deg_s": float(s.max()),
            "p95_slew_deg_s": float(np.percentile(s, 95)),
            "frac_over_slew": float(np.mean(s > slew_limit))}


def wander_metrics(res: WanderResult) -> dict:
    """Pre-registered T4 metrics for a wander result.

    Binding gates (reported here, judged by the caller): hard frame
    violations (subject fraction outside [0, 1] -- must be zero) and
    the arch-7 cumulative wall (tracker+controller, assembled by the
    caller from `controller_wall_s`).  Max slew is SOFT and reported
    only; occupancy is compared against the implied target, not
    gated to a peaked Gaussian the flat band deliberately lacks.
    """
    acc = np.asarray(res.accepted, bool)
    n = int(len(acc))
    n_acc = int(acc.sum())
    spans = []
    for sid in sorted(set(int(s) for s in res.segment_id if s >= 0)):
        m = res.segment_id == sid
        spans.append((float(res.times[m][0]), float(res.times[m][-1])))
    lost_spans = []
    if n_acc and n:
        # Runs of lost samples between the first and last accepted
        # sample, on the sample clock (leading/trailing lost runs are
        # outside any aim span and are not gaps the aim must bridge).
        idx = np.flatnonzero(acc)
        lo_i, hi_i = int(idx[0]), int(idx[-1])
        run_start = None
        for i in range(lo_i, hi_i + 1):
            if not acc[i] and run_start is None:
                run_start = i
            elif acc[i] and run_start is not None:
                lost_spans.append((float(res.times[run_start]),
                                   float(res.times[i - 1])))
                run_start = None
    tracked_span_s = float(sum(b - a for a, b in spans))
    slew = _slew_stats(res.times, res.aim_yaw_deg, res.aim_pitch_deg,
                       res.segment_id, res.slew_deg_s)
    u, v = res.u_frac[acc], res.v_frac[acc]
    lo = float(res.hard_margin_frac)
    return {
        "samples": n,
        "accepted": n_acc,
        "lost": n - n_acc,
        "lost_pct": float(100.0 * (n - n_acc) / n) if n else 0.0,
        "lost_spans": lost_spans,
        "segments": int(len(spans)),
        "tracked_span_s": tracked_span_s,
        "occupancy_u": occupancy_against_implied(u),
        "occupancy_v": occupancy_against_implied(v),
        "max_slew_deg_s": slew["max_slew_deg_s"],
        "p95_slew_deg_s": slew["p95_slew_deg_s"],
        "frac_over_slew": slew["frac_over_slew"],
        "slew_limit_deg_s": float(res.slew_deg_s),
        "hard_frame_violations": int(np.sum(
            (u < 0.0) | (u > 1.0) | (v < 0.0) | (v > 1.0))) if n_acc else 0,
        "hard_margin_violations": int(np.sum(
            (u < lo) | (u > 1 - lo) | (v < lo) | (v > 1 - lo))) if n_acc else 0,
        "controller_wall_s": float(res.wall_s),
        "controller_wall_ratio": float(res.wall_s / tracked_span_s)
        if tracked_span_s > 0 else 0.0,
    }
