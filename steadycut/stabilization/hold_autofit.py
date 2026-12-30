"""Per-window auto-fit for the manual hold: fit the hold gauge at
render time, gate it closed-loop, or refuse before any encode.

The hold law in hold.py needs a gauge (gyro scales + mount) that
render measurements showed does not transfer between windows, so no
gauge is persisted anywhere. Instead, when --hold is given, the
pipeline fits one for this render's own window:

1. Registration stills are rendered through the production renderer
   with a fixed internal recipe (960x720, fov 120, the profile lens,
   legacy stitch), regardless of the output size/fov/framing flags.
   The slots being fitted are the composed slots the encode will
   use, which already carry the requested corner/pitch/framing.
2. At each sampled fit time, the slot s*(t) that makes the still at t
   register against the anchor still is found by Kabsch iteration in
   slot space. The measured rotation
   Delta_F(t) = Psi_F(s*(t))^T Psi_F(anchor slot) is the fit target.
3. (scales, mount) are fitted to those targets in the form
   M_F R(rel_s(t)) M_F^T with M_F = R(rotvec) diag(1, 1, -1) --
   the same scaled integration the hold law consumes.
4. Hold slots are built with the production law, then validation
   stills are rendered from the BUILT hold slots at held-out times
   and registered against the anchor still. That closed-loop check
   is the gate that matters: it verifies the delivered freeze
   itself, not the fit parameters (equivalent gauges fit the same
   targets with very different parameters).

The registration anchor still is rendered at the segment-start
content time. For the fit targets any anchor slot at that content
time gives the same Delta_F (the anchor slot factor cancels between
s* and the anchor), so targets are measured against the unheld
slot there. For the closed-loop check the anchor still is re-rendered
from the law's own mean anchor slot -- the slot whose Psi_F is the
mean delivered rotation of the segment's first second -- so the
validation compares hold stills against exactly the view the law
freezes on. (A slot-space mean of the unheld slots is NOT that
slot: it ignores DELTA_F over the first second and measured 2-5 deg
away from the law anchor on the calibration windows.)

Gates -- every one must pass, else the render refuses BEFORE the
encode, exiting nonzero with the reason. There is no fallback: a
transferred gauge and a silently unheld encode are both wrong
answers to an explicit --hold.
  a. per-target lock: Kabsch inliers >= 200 and final Rk <= 0.5 deg
     (good locks measured 700-1400 inliers; travelling windows
     measured 6-33).
  b. coverage: >= 6 locked fit targets 1.5-2 s apart spanning the
     segment, plus >= 2 interleaved validation targets including
     one in the last 2 s (>= 8 sampled rels in total).
  c. full-fit residual max <= 3 deg. This threshold was set
     in-sample on the two stationary evidence windows (corner
     0.15, ski framing, pitch -12, legacy stitch): start 54
     dur 16 hold 3:15 max 1.99deg and start 44 dur 22 hold 3:17
     max 2.77deg at >=6 targets, margin 0.23deg under 3.0 (see
     FIT_RESIDUAL_MAX_DEG). Gate c is a consistency gate, not
     independent validation; gate d is the safety gate.
  d. closed loop: every validation still registers against the
     anchor still with residual <= T and a passing lock, where
     T = 5 deg. Calibration: a held-out rotation 3 s past the fit
     span once predicted 4.0 deg against its measured target while
     its rendered still still looked frozen, so T admits that point
     with margin. That 4.0deg anchor point is a
     prediction-vs-target residual, a different quantity from the
     closed-loop registration residual gated here. The real
     negative control -- the gauge fitted on the start 54 dur 16
     window applied to the start 44 dur 22 window -- measures
     6.80deg and is refused at the first validation still. The
     legitimate start 54 dur 16 window passes closed-loop at
     4.68deg, so the gap is ~2deg (4.68 vs 6.80).
  e. excitation: sum |Delta_F| over the fit targets > 30 deg, so a
     near-static segment cannot pass on noise-sized targets.

Leave-one-out residuals are computed and recorded in the
certificate but do not gate: at this target count they duplicate
the closed-loop check and are unstable on single-target folds
(a fold removing the only large rotation once moved 13.5 deg).

Cost: stills plus fit plus validation are timed and recorded in
the certificate (target ~30 s per window, hard budget 60 s). The
integrator below is the production integrate() product regrouped
as a parallel prefix scan, so a least-squares evaluation costs
milliseconds instead of a sequential Python loop over 1 kHz
samples; the regrouped product matches the sequential one to
float rounding (verified at the fit targets).
"""

from __future__ import annotations

import math
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from steadycut.stabilization import hold as H
from steadycut.stabilization import orientation as O
from steadycut.stabilization.vqf_level import quat_to_mat

# Gate thresholds (see module docstring for the calibration evidence).
LOCK_MIN_INLIERS = 200
LOCK_MAX_RK_DEG = 0.5
# Fit-residual ceiling. Per-target registration noise is ~1deg (s*
# lock tolerance 0.5deg plus far/near-feature parallax spread of
# 0.4-1.2deg measured on the start 44 dur 22 hold 3:17 window's
# stills). The shipped certificate maxima on the two evidence
# windows (corner 0.15, ski framing, pitch -12, legacy stitch) are
# 1.99deg (start 54 dur 16, hold 3:15) and 2.77deg (start 44 dur
# 22, hold 3:17) at >=6 targets: margin 0.23deg under 3.0. The
# 4-target early-fit maxima (1.07-1.23deg) understated the max at
# production sampling density. This threshold was set in-sample
# on those two windows. 3deg keeps gate (c) meaningful against
# infeasible fits as a consistency gate; gate (d), the
# closed-loop check at T=5deg, is the safety gate. This wording
# is not independent validation.
FIT_RESIDUAL_MAX_DEG = 3.0
CLOSED_LOOP_T_DEG = 5.0
EXCITATION_MIN_DEG = 30.0
MIN_FIT_TARGETS = 6
MIN_SAMPLED = 8
MAX_SSTAR_ITERS = 8

# Fixed internal registration recipe, independent of output flags.
STILL_SIZE = (960, 720)
STILL_FOV = 120.0
# Renderer bearing calibration for the fixed still recipe (960x720 at
# fov 120): fx/fy measured from sent-angle probe renders, anisotropic
# because the v360 vertical fov makes fy differ from fx.
STILL_FX = 277.13
STILL_FY = 360.0
# Pixel y-flip conjugating a pixel-frame Kabsch rotation into slot
# space for the s* update (the update this calibration converged with).
_CMAT = np.diag([1.0, -1.0, 1.0])
_REFLECT = np.diag([1.0, 1.0, -1.0])


class HoldRefusal(ValueError):
    """A --hold gate failed; the caller refuses before encoding."""


def _wrap180(a):
    return (np.asarray(a, float) + 180.0) % 360.0 - 180.0


def _angle_of(R) -> float:
    return float(np.degrees(np.arccos(
        np.clip((np.trace(np.asarray(R, float)) - 1.0) / 2.0, -1.0, 1.0))))


def _mat_to_quat(R) -> np.ndarray:
    return H._mat_to_quat_batch(np.asarray(R, float)[None])[0]


def _psi_of_sent(sent) -> np.ndarray:
    sent = np.asarray(sent, float).reshape(3)
    return H.psi_f_from_sent(np.array([sent[0]]), np.array([sent[1]]),
                             np.array([sent[2]]))[0]


def _sent_of_quat(q) -> np.ndarray:
    y, p, r = H.sent_from_quat(np.asarray(q, float)[None])
    return np.array([_wrap180(y[0]), p[0], _wrap180(r[0])])


def plan_samples(window, t_knots):
    """Fit/validation sample knot indices for a hold segment.

    Fit targets sit L/n apart (n = max(6, ceil(L/2))), which keeps
    their spacing inside 1.5-2 s for every L >= HOLD_MIN_S, spanning
    the segment up to its end. Validation targets interleave at fit
    midpoints, with one forced into the last 2 s. Times snap to the
    nearest path knot; snaps must stay distinct and validation must
    not land on a fit knot, else coverage is impossible here.
    """
    start, end = float(window[0]), float(window[1])
    t_knots = np.asarray(t_knots, float)
    seg_len = end - start
    n_fit = max(MIN_FIT_TARGETS, math.ceil(seg_len / 2.0))
    spacing = seg_len / n_fit
    fit_offsets = [start + spacing * (i + 1) for i in range(n_fit)]
    midpoints = [start + spacing * (i + 0.5) for i in range(1, n_fit)]
    val_offsets = []
    for off in (midpoints[0], midpoints[len(midpoints) // 2], end - 1.0):
        if all(abs(off - v) > 1e-9 for v in val_offsets):
            val_offsets.append(float(off))

    def snap(off, excluded):
        idx = int(np.argmin(np.abs(t_knots - off)))
        if idx not in excluded:
            return idx
        for cand in (idx - 1, idx + 1, idx - 2, idx + 2):
            if 0 <= cand < len(t_knots) and cand not in excluded \
                    and start - 1e-9 <= t_knots[cand] <= end + 1e-9:
                return cand
        raise HoldRefusal(
            f"hold gate (coverage): no free path knot near {off:g}s for "
            "a registration target; the render window's knots cannot "
            "cover this segment")

    fit_idx = []
    taken = set()
    for off in fit_offsets:
        idx = snap(off, taken)
        taken.add(idx)
        fit_idx.append(idx)
    val_idx = []
    for off in val_offsets:
        idx = snap(off, taken)
        taken.add(idx)
        val_idx.append(idx)
    fit_times = [float(t_knots[i]) for i in fit_idx]
    val_times = [float(t_knots[i]) for i in val_idx]
    if len(fit_idx) < MIN_FIT_TARGETS or len(fit_idx) + len(val_idx) < MIN_SAMPLED:
        raise HoldRefusal(
            "hold gate (coverage): only "
            f"{len(fit_idx) + len(val_idx)} registration targets fit "
            f"inside {start:g}:{end:g}s (need >={MIN_SAMPLED})")
    if not any(t >= end - 2.0 for t in val_times):
        raise HoldRefusal(
            "hold gate (coverage): no validation target in the last "
            f"2s of {start:g}:{end:g}s")
    return fit_idx, val_idx, fit_times, val_times


def kabsch_register(cur_png, anc_png):
    """ORB/Kabsch registration of one still against the anchor still.

    Returns (R, inliers, used): R rotates current-still bearings onto
    anchor bearings (None when no lock is possible), inliers is the
    RANSAC homography inlier count behind the Kabsch fit.
    """
    import cv2

    cv2.setRNGSeed(0)
    img_c = cv2.imread(str(cur_png))
    img_a = cv2.imread(str(anc_png))
    if img_c is None or img_a is None:
        return None, 0, 0
    gc = cv2.cvtColor(img_c, cv2.COLOR_BGR2GRAY)
    ga = cv2.cvtColor(img_a, cv2.COLOR_BGR2GRAY)
    orb = cv2.ORB_create(nfeatures=5000)
    k1, d1 = orb.detectAndCompute(gc, None)
    k2, d2 = orb.detectAndCompute(ga, None)
    if d1 is None or d2 is None:
        return None, 0, 0
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = sorted(bf.match(d1, d2), key=lambda m: m.distance)[:1500]
    if len(matches) < 20:
        return None, len(matches), 0
    src = np.float32([k1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
    dst = np.float32([k2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
    hom, mask = cv2.findHomography(src, dst, cv2.RANSAC, 3.0)
    if hom is None or mask is None:
        return None, len(matches), 0
    sel = mask.ravel().astype(bool)
    pc, pa = src[sel, 0].astype(float), dst[sel, 0].astype(float)
    n_inl = int(sel.sum())
    if len(pc) < 15:
        return None, len(pc), n_inl
    K = np.array([[STILL_FX, 0, (STILL_SIZE[0] - 1) / 2.0],
                  [0, STILL_FY, (STILL_SIZE[1] - 1) / 2.0],
                  [0, 0, 1.0]])
    Ki = np.linalg.inv(K)
    bc = (Ki @ np.column_stack([pc, np.ones(len(pc))]).T).T
    bc /= np.linalg.norm(bc, axis=1, keepdims=True)
    ba = (Ki @ np.column_stack([pa, np.ones(len(pa))]).T).T
    ba /= np.linalg.norm(ba, axis=1, keepdims=True)
    U, _, Vt = np.linalg.svd(bc.T @ ba)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1] *= -1
        R = Vt.T @ U.T
    return R, n_inl, int(len(pc))


def _render_still(source, lens, render_start, rel_t, sent, dest_png):
    """One fixed-recipe registration still at content time rel_t."""
    import cv2

    from steadycut.render.reframe import ControlPoint, render
    from steadycut.render.stitch import StitchSpec

    cp = ControlPoint(t=0.0, yaw=float(sent[0]), pitch=float(sent[1]),
                      roll=float(sent[2]), fov=STILL_FOV)
    mp4 = str(Path(dest_png).with_suffix(".mp4"))
    render(source, mp4, [cp], size=STILL_SIZE, geometry=lens,
           stitch=StitchSpec(method="legacy"),
           start=float(render_start) + float(rel_t), duration=0.2,
           frames=3, include_audio=False, preset="ultrafast")
    cap = cv2.VideoCapture(mp4)
    cap.set(cv2.CAP_PROP_POS_FRAMES, 1)
    ok, frame = cap.read()
    cap.release()
    Path(mp4).unlink(missing_ok=True)
    if not ok:
        raise HoldRefusal(
            f"registration still at {rel_t:g}s could not be rendered")
    if not cv2.imwrite(str(dest_png), frame):
        raise HoldRefusal(
            f"registration still at {rel_t:g}s could not be written")


def _prefix_quats(deltas):
    """Cumulative quaternion product by parallel prefix scan.

    Same product O.integrate forms sequentially (d0, d0*d1, ...),
    regrouped into log2(N) vectorised levels; normalising each level
    keeps the unit quats from drifting. Matches the sequential
    product to float rounding at the fit targets.
    """
    q = np.asarray(deltas, float).copy()
    off = 1
    while off < len(q):
        left = q[:-off].copy()
        right = q[off:].copy()
        q[off:] = O._normalise(O._mul(left, right))
        off *= 2
    return q


def _integrate_fast(t, gyro_scaled):
    rate = np.radians(np.asarray(gyro_scaled, float))
    dt = np.gradient(np.asarray(t, float))[:, None]
    return _prefix_quats(O.from_rotvec(rate * dt))


def _fit_one_start(resid_fn, x0, use, max_nfev=300):
    from scipy.optimize import least_squares

    sol = least_squares(resid_fn, np.asarray(x0, float), args=(use,),
                        method="lm", max_nfev=max_nfev)
    return sol.x


@dataclass
class _FitModel:
    """Scaled-integration model over one segment slice, for the fit."""

    t_slice: np.ndarray
    body: np.ndarray          # unsigned (pitch, yaw, roll) gyro columns
    idx_of_time: dict         # fit time -> slice index
    target_mats: dict         # fit time -> measured Delta_F
    target_rv_deg: dict       # fit time -> target rotvec in degrees

    def unpack(self, x):
        mount = quat_to_mat(O.from_rotvec(
            np.radians(np.asarray(x[:3], float)[None])))[0] @ _REFLECT
        return mount, np.asarray(x[3:6], float)

    def predicted(self, x, t):
        mount, scales = self.unpack(x)
        qs = _integrate_fast(self.t_slice, self.body * scales[None, :])
        i = self.idx_of_time[t]
        rel_q = O._mul(O._conj(qs[0][None]), qs[i][None])
        rot = quat_to_mat(O._normalise(rel_q))[0]
        return mount @ rot @ mount.T

    def residuals(self, x, use):
        mount, scales = self.unpack(x)
        qs = _integrate_fast(self.t_slice, self.body * scales[None, :])
        ref = O._conj(qs[0][None])
        out = []
        for t in use:
            rel_q = O._mul(ref, qs[self.idx_of_time[t]][None])
            rot = quat_to_mat(O._normalise(rel_q))[0]
            dm = mount @ rot @ mount.T
            rv = np.degrees(O.to_rotvec(_mat_to_quat(dm)[None]))[0]
            out.append(rv - self.target_rv_deg[t])
        return np.concatenate(out)

    def angle_residual(self, x, t) -> float:
        err = self.predicted(x, t) @ self.target_mats[t].T
        return _angle_of(err)


_FIT_STARTS = [
    [0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
    [180.0, 0.0, 0.0, 1.0, 1.0, 1.0],
    [0.0, 180.0, 0.0, 1.0, 1.0, 1.0],
    [0.0, 0.0, 180.0, 1.0, 1.0, 1.0],
    [90.0, 0.0, 90.0, 1.0, 1.0, 1.0],
]


def _gauge_of_x(model: _FitModel, x) -> H.HoldGauge:
    mount, scales = model.unpack(x)
    return H.HoldGauge(scales=tuple(float(s) for s in scales),
                       mount=tuple(tuple(float(v) for v in row) for row in mount))


def _best_fit(model: _FitModel, use, starts):
    best = None
    for x0 in starts:
        try:
            x = _fit_one_start(model.residuals, x0, use)
        except Exception:
            continue
        angs = [model.angle_residual(x, t) for t in use]
        if best is None or max(angs) < best[0]:
            best = (max(angs), x, angs)
    if best is None:
        raise HoldRefusal("hold gate (fit): gauge fit did not converge "
                          "from any start")
    return best


def gate_coverage(n_locked, n_sampled):
    if n_locked < MIN_FIT_TARGETS:
        raise HoldRefusal(
            f"hold gate (coverage): only {n_locked} fit targets locked "
            f"(need >={MIN_FIT_TARGETS}); the segment does not stay in "
            "anchor overlap (a travelling window refuses here)")
    if n_sampled < MIN_SAMPLED:
        raise HoldRefusal(
            f"hold gate (coverage): only {n_sampled} sampled targets "
            f"(need >={MIN_SAMPLED})")


def gate_excitation(target_angles_deg):
    total = float(np.sum(target_angles_deg))
    if total <= EXCITATION_MIN_DEG:
        raise HoldRefusal(
            f"hold gate (excitation): sum |Delta_F| over fit targets is "
            f"{total:.1f}deg (need >{EXCITATION_MIN_DEG:g}deg); the "
            "segment barely rotates, so a gauge fit would be noise")
    return total


def gate_fit_residuals(angles_deg):
    worst = float(max(angles_deg)) if angles_deg else math.inf
    if worst > FIT_RESIDUAL_MAX_DEG:
        raise HoldRefusal(
            f"hold gate (fit residual): worst residual {worst:.2f}deg "
            f"exceeds {FIT_RESIDUAL_MAX_DEG:g}deg; no (scales, mount) "
            "in the pinned form explains this window's registrations")
    return worst


def gate_closed_loop(results):
    """results: iterable of (t, residual_deg|None, inliers)."""
    worst = 0.0
    for t, residual, inliers in results:
        if residual is None or inliers < LOCK_MIN_INLIERS:
            raise HoldRefusal(
                f"hold gate (closed loop): validation still at {t:g}s "
                f"does not lock against the anchor still "
                f"({inliers} inliers, need >={LOCK_MIN_INLIERS})")
        worst = max(worst, float(residual))
        if residual > CLOSED_LOOP_T_DEG:
            raise HoldRefusal(
                f"hold gate (closed loop): validation still at {t:g}s "
                f"registers {residual:.2f}deg off the anchor still "
                f"(threshold {CLOSED_LOOP_T_DEG:g}deg); the built hold "
                "does not freeze this window")
    return worst


def fit_and_validate_hold(source, lens, render_start, points, t_imu, gyro,
                          axis_map, window, *, gauge_override=None,
                          still_fn=None, register_fn=None):
    """Auto-fit the gauge for this window, gate it, build hold slots.

    Returns (held_points, cert_hold, gauge). Every gate failure
    raises HoldRefusal before the caller encodes anything.
    `gauge_override` is a test-only seam (no CLI surface): it
    substitutes a caller-supplied gauge for the fit so the
    closed-loop gate can be exercised against a known-wrong gauge.
    `still_fn(rel_t, sent, dest_png)` and
    `register_fn(cur_png, anc_png) -> (R, inliers, used)` default to
    the production renderer and Kabsch registration.
    """
    t_start = time.monotonic()
    start, end = float(window[0]), float(window[1])
    pts = list(points)
    t_knots = np.array([float(p.t) for p in pts], float)
    pre_hold_sent = np.array([[float(p.yaw), float(p.pitch), float(p.roll)]
                               for p in pts], float)
    fit_idx, val_idx, fit_times, val_times = plan_samples(window, t_knots)
    if register_fn is None:
        register_fn = kabsch_register

    still_count = [0]

    def counted_still(rel_t, sent, dest):
        still_count[0] += 1
        if still_fn is not None:
            still_fn(float(rel_t), np.asarray(sent, float), dest)
        else:
            _render_still(source, lens, render_start, rel_t, sent, dest)

    with tempfile.TemporaryDirectory(prefix="steadycut-hold-") as tmp:
        tmpd = Path(tmp)

        def still_path(name):
            return tmpd / f"{name}.png"

        # Provisional anchor: unheld slot at the segment-start
        # content time. Fit targets measured against it are the same
        # Delta_F the mean-anchor registration would give (see the
        # module docstring); the mean anchor slot itself is rendered
        # below for the closed-loop check.
        i_anchor = int(np.argmin(np.abs(t_knots - start)))
        anchor_sent0 = pre_hold_sent[i_anchor]
        anchor_q0 = H.quat_from_sent(*[np.array([a]) for a in anchor_sent0])
        anchor_q0 = np.asarray(anchor_q0, float)[0]
        psi_anchor0 = _psi_of_sent(anchor_sent0)
        anc_prov_png = still_path("anchor_prov")
        counted_still(start, anchor_sent0, anc_prov_png)

        # --- measure s*(t) at the fit times (gate a locks) ----------
        locks = []
        targets = {}
        target_angles = {}
        prev_slot_q = None
        for done, (idx, t) in enumerate(zip(fit_idx, fit_times)):
            # s* search starts, in order: the anchor slot (the
            # early fit's E start), this knot's unheld slot, and
            # the previous target's converged s* (continuity). The
            # first start that locks wins; a registration that fails
            # or wanders from one start retries from the next.
            pre_hold_q = O._normalise(np.asarray(H.quat_from_sent(
                *[np.array([a]) for a in pre_hold_sent[idx]]),
                float))[0]
            start_quats = [anchor_q0, pre_hold_q]
            if prev_slot_q is not None:
                start_quats.append(prev_slot_q)
            rk_deg, inliers = None, 0
            slot_q = anchor_q0
            locked = False
            for q0 in start_quats:
                slot_q = q0
                rk_deg, inliers = None, 0
                for _ in range(MAX_SSTAR_ITERS):
                    cur_png = still_path(f"sstar_{done}")
                    counted_still(t, _sent_of_quat(slot_q), cur_png)
                    R, inliers, _used = register_fn(cur_png, anc_prov_png)
                    if R is None:
                        rk_deg = None
                        break
                    rk_deg = _angle_of(R)
                    if rk_deg <= LOCK_MAX_RK_DEG:
                        break
                    rel_r = _CMAT @ np.asarray(R, float) @ _CMAT.T
                    slot_q = O._normalise(O._mul(
                        _mat_to_quat(rel_r)[None], slot_q[None]))[0]
                locked = (rk_deg is not None
                          and rk_deg <= LOCK_MAX_RK_DEG
                          and inliers >= LOCK_MIN_INLIERS)
                if locked:
                    break
            if locked:
                prev_slot_q = slot_q
            locks.append({"t_s": float(t), "inliers": int(inliers),
                          "rk_deg": (None if rk_deg is None
                                     else round(float(rk_deg), 4)),
                          "locked": bool(locked)})
            if locked:
                delta = _psi_of_sent(_sent_of_quat(slot_q)).T @ psi_anchor0
                targets[float(t)] = delta
                target_angles[float(t)] = _angle_of(delta)
            remaining = len(fit_times) - done - 1
            n_locked = sum(1 for lk in locks if lk["locked"])
            if n_locked + remaining < MIN_FIT_TARGETS:
                raise HoldRefusal(
                    "hold gate (coverage): only "
                    f"{n_locked} of {done + 1} fit targets locked so far "
                    f"and at most {n_locked + remaining} can lock "
                    f"(need >={MIN_FIT_TARGETS}); the segment does not "
                    "stay in anchor overlap")

        locked_times = [float(t) for t in fit_times
                        if targets.get(float(t)) is not None]
        gate_coverage(len(locked_times), len(fit_times) + len(val_times))
        excitation = gate_excitation([target_angles[t] for t in locked_times])

        # --- fit the gauge (or take the test override) ---------------
        t_imu = np.asarray(t_imu, float)
        gyro = np.asarray(gyro, float)
        cols = [axis_map.pitch[0], axis_map.yaw[0], axis_map.roll[0]]
        body = gyro[:, cols]
        i_ref = int(np.argmin(np.abs(t_imu - start)))
        i_last = max(int(np.argmin(np.abs(t_imu - t))) for t in locked_times)
        t_slice = t_imu[i_ref:i_last + 1]
        idx_of_time = {t: int(np.argmin(np.abs(t_slice - t)))
                       for t in locked_times}
        model = _FitModel(
            t_slice=t_slice, body=body[i_ref:i_last + 1],
            idx_of_time=idx_of_time, target_mats=targets,
            target_rv_deg={t: np.degrees(O.to_rotvec(
                _mat_to_quat(targets[t])[None]))[0] for t in locked_times})

        if gauge_override is not None:
            gauge = gauge_override
            mount = np.asarray(gauge.mount, float)
            scales = np.asarray(gauge.scales, float)
            x_over = np.concatenate([
                np.degrees(O.to_rotvec(_mat_to_quat(
                    mount @ _REFLECT)[None]))[0], scales])
            # _REFLECT is its own inverse; mount = R(rv) @ _REFLECT
            # gives R(rv) = mount @ _REFLECT.
            fit_angles = [model.angle_residual(x_over, t)
                          for t in locked_times]
            fit_max = float(max(fit_angles))
            loo: dict = {}
        else:
            fit_max, x_best, fit_angles = _best_fit(
                model, locked_times, _FIT_STARTS)
            gate_fit_residuals(fit_angles)
            gauge = _gauge_of_x(model, x_best)
            loo = {}
            for held in locked_times:
                use = [t for t in locked_times if t != held]
                _m, x_loo, _a = _best_fit(
                    model, use, [x_best, _FIT_STARTS[0]])
                loo[held] = model.angle_residual(x_loo, held)

        # --- build hold slots under the production law ---------------
        held_points, info = H.apply_hold_to_points(
            points, t_imu, gyro, axis_map, gauge, (start, end))

        # Mean anchor slot: Psi_F(slot) = the law's anchor rotation
        # (mean delivered view of the first second), rendered at the
        # segment-start content time as the closed-loop reference.
        anchor_rot = quat_to_mat(
            np.asarray(info["anchor_delivered_quat"], float)[None])[0]
        ay, ap, ar = H.sent_from_psi_f(anchor_rot[None])
        mean_anchor_sent = np.array([float(_wrap180(ay[0])), float(ap[0]),
                                     float(_wrap180(ar[0]))])
        anc_mean_png = still_path("anchor_mean")
        counted_still(start, mean_anchor_sent, anc_mean_png)

        # --- gate d: closed loop on held-out validation stills -------
        held_list = list(held_points)
        val_results = []
        for k, idx in enumerate(val_idx):
            hp = held_list[idx]
            cur_png = still_path(f"valid_{k}")
            counted_still(val_times[k],
                          [float(hp.yaw), float(hp.pitch), float(hp.roll)],
                          cur_png)
            R, inliers, _used = register_fn(cur_png, anc_mean_png)
            residual = None if R is None else _angle_of(R)
            val_results.append(({
                "t_s": float(val_times[k]),
                "residual_deg": (None if residual is None
                                 else round(float(residual), 4)),
                "inliers": int(inliers),
                "threshold_deg": CLOSED_LOOP_T_DEG,
            }, residual, int(inliers)))
        gate_closed_loop([(v[0]["t_s"], v[1], v[2]) for v in val_results])

    cert = {
        "start_s": start,
        "end_s": end,
        "length_s": end - start,
        "hold_warn": bool(H.hold_warns((start, end))),
        "blend_s": H.BLEND_S,
        "autofit": {
            "gauge": gauge.to_dict(),
            "fit_times_s": [float(t) for t in locked_times],
            "validation_times_s": [float(t) for t in val_times],
            "locks": locks,
            "fit_residuals_deg": {
                str(float(t)): round(float(a), 4)
                for t, a in zip(locked_times, fit_angles)},
            "fit_residual_max_deg": round(float(fit_max), 4),
            "loo_residuals_deg": {
                str(float(t)): round(float(a), 4) for t, a in loo.items()},
            "loo_worst_deg": (round(float(max(loo.values())), 4)
                              if loo else None),
            "excitation_deg": round(float(excitation), 4),
            "validation": [v[0] for v in val_results],
            "still_count": int(still_count[0]),
            "fit_validate_s": round(time.monotonic() - t_start, 3),
        },
    }
    return held_points, cert, gauge
