"""Pixel horizon-lock corrective layer: estimator, gates, projection.

Pins:
1. Estimator recovery: planted sphere-up poles are recovered from
   synthetic dark-vertical sphere frames (the production estimator,
   1024x512 tap size).
2. Excursion pin (fail-on-parent): slots at excursion pitch
   (u_y ~ 0.28, pitch_b ~ -45 deg) with a planted sphere-vs-predicted
   offset following the measured span pattern (level/excursion/level
   rotvecs, excursion peak frame) deliver >=15 deg parent tilt
   against the planted pole; the production correction (fit -> gate
   -> smooth -> project) must NOT chase that amplified pole tilt:
   its delivered roll change stays inside the 5 deg cap and the
   delivered frame stays within 5 deg of the GYRO-predicted up.
   (Locking to the pole at excursion is the behaviour this pin
   guards against: a ~5 deg sphere offset amplified x3.6 by 1/u_y.)
3. Degrade pins: blank/whiteout frames yield no correction and
   unchanged rolls; fits >10 deg from prediction (plane flips) are
   rejected wholesale; a correction that would land the up at/below
   the view plane is skipped per point.
4. Smoothing bounds: magnitude clamp and rate cap hold on a step
   series (the median stage must not let a step through unbounded),
   and the rate cap holds on the merged series across deadband
   boundaries, with deadband nodes exact zero.
5. render() plumbing: dry-run/legacy records state why the layer did
   not run, and the default (no horizon_lock) is unchanged.
"""

import shutil
import subprocess

import cv2
import numpy as np
import pytest

from steadycut.framing.subject_coords import (apply_horizon_correction,
                                              predicted_up_series,
                                              view_matrix)
from steadycut.render.horizon_lock import (FIT_PRED_DEADBAND_DEG,
                                           SphereUpFit,
                                           angle_between_deg,
                                           build_correction,
                                           extract_tap_frames,
                                           fit_sphere_up,
                                           measure_and_correct,
                                           minimal_rotvec_deg,
                                           smooth_correction,
                                           tap_filtergraph)
from steadycut.render.reframe import ControlPoint, render
from steadycut.render.stitch import StitchSpec
from steadycut.stabilization import orientation as _O
from steadycut.stabilization.vqf_level import quat_to_mat as _q2m


def _synthetic_sphere(n_true, seed=7, w=1024, h=512, n_trees=70):
    """Bright equirect with dark trees along meridians of n_true."""
    rng = np.random.default_rng(seed)
    pole = np.asarray(n_true, float)
    pole = pole / np.linalg.norm(pole)
    yy = np.linspace(235, 185, h)[:, None]
    img = np.clip(yy + rng.normal(0, 6, (h, w)), 0, 255).astype(np.uint8)
    img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    a = np.array([1., 0, 0]) if abs(pole[0]) < 0.9 else np.array([0., 1., 0])
    e1 = a - pole * (a @ pole)
    e1 = e1 / np.linalg.norm(e1)
    e2 = np.cross(pole, e1)

    def px(d):
        az = np.arctan2(d[0], d[2])  # mirrored-azimuth estimator conv.
        el = np.arcsin(np.clip(d[1], -1, 1))
        return ((-az / (2 * np.pi)) % 1.0) * w, (0.5 - el / np.pi) * h

    for _ in range(n_trees):
        phi = rng.uniform(0, 2 * np.pi)
        e = np.cos(phi) * e1 + np.sin(phi) * e2
        s = np.radians(np.linspace(-68, 68, 60))
        pts = np.cos(s)[:, None] * e + np.sin(s)[:, None] * pole
        pix = np.array([px(p) for p in pts])
        val = int(rng.integers(35, 95))
        for j in range(len(pix) - 1):
            p1, p2 = pix[j], pix[j + 1]
            if abs(p1[0] - p2[0]) > w / 2:
                continue
            cv2.line(img, tuple(np.round(p1).astype(int)),
                     tuple(np.round(p2).astype(int)), (val, val, val), 3)
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def test_estimator_recovers_planted_poles():
    for name, n in [("up", [0., 1., 0.]),
                    ("tilt15x", [0.259, 0.966, 0.]),
                    ("tilt15z", [0., 0.966, 0.259]),
                    ("oblique", [0.31, 0.90, 0.30])]:
        for seed in (7, 11):
            fit = fit_sphere_up(_synthetic_sphere(n, seed))
            assert fit is not None, (name, seed)
            assert angle_between_deg(fit.n, n) < 1.0, (name, seed)


def test_estimator_pred_referenced_at_excursion_attitude():
    # At excursion attitude the predicted up sits ~33 deg from sphere
    # +Y. A +Y-referenced meridian preselect then rejects most true
    # verticals and biases the pole back toward +Y (measured span-mean
    # compression on the same window). Referenced to pred, the fit recovers.
    pred = np.array([0.42, 0.845, -0.33])
    pred = pred / np.linalg.norm(pred)
    # Planted true pole: pred rotated 6 deg about sphere x-ish axis.
    ax = np.array([1.0, 0.1, 0.2])
    ax = ax / np.linalg.norm(ax)
    th = np.radians(6.0)
    K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
    R = np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * (K @ K)
    n_true = R @ pred
    for seed in (7, 11):
        fit = fit_sphere_up(_synthetic_sphere(n_true, seed), pred=pred)
        assert fit is not None
        assert angle_between_deg(fit.n, n_true) < 1.5, seed


# Measured excursion-window pattern (sphere frame, deg): slot anchors
# (yaw_b, pitch_b, u_y of predicted up) and planted offset rotvecs
# (span means level/excursion/level, excursion = peak frame).
_ANCH = [(0.0, -13.7, -30.7, 0.858), (7.5, -60.4, -43.5, 0.279),
         (15.0, -52.0, -21.0, 0.856)]
_RV = [(0.0, (-2.18, 0.95, 2.74)), (7.5, (-5.63, 3.16, 1.21)),
       (15.0, (-3.50, 0.37, -4.20))]


def _lerp3(t, table, col):
    ts = [r[0] for r in table]
    return np.array([np.interp(t, ts, [r[col][i] for r in table])
                     for i in range(3)])


def _slot_and_pred(t):
    yaw, pitch, uy = [float(np.interp(t, [r[0] for r in _ANCH],
                                      [r[i] for r in _ANCH]))
                      for i in (1, 2, 3)]
    u_tgt = np.array([0., uy, -np.sqrt(max(0., 1 - uy * uy))])
    n_pred = view_matrix(yaw, pitch, 0.0).T @ u_tgt
    slot = (yaw, pitch, 0.0)  # tilt_pred = 0 by the u_tgt form
    return slot, n_pred / np.linalg.norm(n_pred)


def _true_up(t):
    slot, n_pred = _slot_and_pred(t)
    rv = _lerp3(t, _RV, 1)
    R = _q2m(_O.from_rotvec(np.radians(rv).reshape(1, 3)))[0]
    return slot, n_pred, R @ n_pred


def _tilt(slot, n):
    u = view_matrix(*slot) @ n
    return float(np.degrees(np.arctan2(u[0], u[1])))


def test_excursion_pin_parent_fails_corrected_passes():
    times = np.arange(0, 15.01, 0.5)
    fits, preds, slots = [], [], []
    for t in times:
        slot, n_pred, n_true = _true_up(float(t))
        slots.append(slot)
        preds.append(n_pred)
        fits.append(fit_sphere_up(
            _synthetic_sphere(n_true, seed=int(t * 2) + 3)))
    correction, stats = build_correction(times, fits, np.array(preds))
    # The planted level-span offsets (3.6 / 5.5 deg sphere) fall in
    # the deadband; only the excursion peak region gates through.
    assert stats["applied"] and stats["n_deadband"] > 0
    assert stats["n_gated"] < len(times)
    pts = [ControlPoint(t=float(t), yaw=s[0], pitch=s[1], roll=s[2])
           for t, s in zip(times, slots)]
    new = apply_horizon_correction(pts, correction[0], correction[1],
                                   times, np.array(preds),
                                   coverage=(0.0, 15.0))

    def tilt_at(t, series, which):
        i = int(round(t / 0.5))
        _slot, n_pred, n_true = _true_up(t)
        n = n_true if which == "true" else n_pred
        p = series[i]
        return _tilt((p.yaw, p.pitch, p.roll), n)

    # Fail-on-parent: the uncorrected excursion peak banks >= 15 deg
    # against the planted pole (the pre-fix behaviour chased this).
    assert abs(tilt_at(7.5, pts, "true")) >= 15.0
    # The correction's delivered roll change at the peak is capped
    # at 5 deg (and binds: it is not zeroed by the deadband there),
    # with the parent tilt's sign preserved.
    i75 = int(round(7.5 / 0.5))
    delta75 = new[i75].roll - pts[i75].roll
    assert abs(delta75) <= 5.001, delta75
    assert abs(delta75) >= 4.5, delta75
    assert np.sign(delta75) == np.sign(tilt_at(7.5, pts, "true"))
    # Corrected: the delivered frame stays within 5 deg of the
    # GYRO-predicted up at every excursion anchor (the pre-fix lock
    # rotated it +17.7/+22.1 deg AWAY from gyro at t+6/t+9).
    for t in (6.0, 7.5, 9.0):
        assert abs(tilt_at(t, new, "pred")) <= 5.001, t
        # ...and never rolls further than the cap anywhere here.
        i = int(round(t / 0.5))
        assert abs(new[i].roll - pts[i].roll) <= 5.001, t


def _excursion_pred_and_rv(sphere_deg, sign=1.0, uy=0.27):
    """Excursion slot + predicted up + planted sphere offset.

    Slot at the measured excursion aim (yaw_b -60.4, pitch_b -43.5)
    whose predicted up delivers u = (0, uy, -sqrt(1-uy^2)) in view
    coords (gyro tilt 0 by construction). The planted true up is
    that vector rotated by theta about the view z axis, with theta
    chosen so the SPHERE angle between pred and true is exactly
    sphere_deg: sphere angle and delivered tilt then differ by the
    1/u_y amplification (5 deg sphere -> ~18.7 deg delivered).
    """
    yaw, pitch = -60.4, -43.5
    uz = -np.sqrt(1.0 - uy * uy)
    u_pred = np.array([0.0, uy, uz])
    cos_th = (np.cos(np.radians(sphere_deg)) - uz * uz) / (uy * uy)
    theta = float(np.degrees(np.arccos(np.clip(cos_th, -1.0, 1.0))))
    u_true = np.array([sign * uy * np.sin(np.radians(theta)),
                       uy * np.cos(np.radians(theta)), uz])
    view = view_matrix(yaw, pitch, 0.0)
    n_pred = view.T @ u_pred
    n_true = view.T @ u_true
    return (yaw, pitch), n_pred, n_true, sign * theta


def test_cap_binds_exactly_at_excursion_sign_preserved():
    # Hermetic amplification pin (fails on the pre-cap code, which
    # delivered the full ~18.7 deg): a 5 deg sphere-frame pole
    # offset at u_y = 0.27 must produce a delivered roll delta of
    # exactly the 5 deg cap -- not ~19 deg, and not zero.
    for sign in (1.0, -1.0):
        (yaw, pitch), n_pred, n_true, delivered = _excursion_pred_and_rv(
            5.0, sign=sign)
        assert abs(angle_between_deg(n_pred, n_true) - 5.0) < 1e-9
        assert abs(abs(delivered) - 18.0) < 1.5  # the amplification
        rv = minimal_rotvec_deg(n_pred, n_true)
        pts = [ControlPoint(t=0.0, yaw=yaw, pitch=pitch, roll=0.0)]
        out = apply_horizon_correction(
            pts, np.array([0.0]), np.array([rv]),
            np.array([0.0]), np.array([n_pred]))
        delta = out[0].roll - pts[0].roll
        assert np.sign(delta) == sign
        assert abs(abs(delta) - 5.0) < 1e-6, (sign, delta)


def test_cap_does_not_bind_below_cap():
    # A 1 deg sphere offset at u_y = 0.27 delivers ~3.7 deg: under
    # the cap, so the correction passes through unchanged (the cap
    # is a bound, not headroom to spend at level slots).
    (yaw, pitch), n_pred, n_true, delivered = _excursion_pred_and_rv(1.0)
    rv = minimal_rotvec_deg(n_pred, n_true)
    pts = [ControlPoint(t=0.0, yaw=yaw, pitch=pitch, roll=0.0)]
    out = apply_horizon_correction(
        pts, np.array([0.0]), np.array([rv]),
        np.array([0.0]), np.array([n_pred]))
    assert abs((out[0].roll - pts[0].roll) - delivered) < 1e-9


def _fit_at_angle_deg(ang_deg):
    # Unit vector ang_deg from [0, 1, 0], rotated about the x axis.
    th = np.radians(ang_deg)
    return SphereUpFit(n=np.array([0.0, np.cos(th), np.sin(th)]),
                       n_candidates=60, inlier_frac=0.8,
                       resid_med_deg=2.0)


def test_deadband_zeroes_below_threshold_and_keeps_above():
    pred = np.array([0.0, 1.0, 0.0])
    times = np.arange(7) * 0.5
    preds = np.tile(pred, (len(times), 1))
    # Every fit inside the deadband -> no correction at all.
    correction, stats = build_correction(
        times, [_fit_at_angle_deg(3.0) for _ in times], preds)
    assert correction is None and not stats["applied"]
    assert stats["n_deadband"] == len(times)
    assert stats["n_gated"] == 0
    # Every fit above the deadband -> correction applied.
    correction, stats = build_correction(
        times, [_fit_at_angle_deg(9.0) for _ in times], preds)
    assert correction is not None and stats["applied"]
    assert stats["n_gated"] == len(times) and stats["n_deadband"] == 0
    assert np.linalg.norm(correction[1], axis=1).max() > 0.0
    # Step series: above-deadband samples first, deadband after --
    # the returned series ends in an exact-zero node at the last
    # deadband sample time (interpolation ramps to it).
    times = np.arange(8) * 0.5
    preds = np.tile(pred, (len(times), 1))
    fits = ([_fit_at_angle_deg(9.0) for _ in range(4)]
            + [_fit_at_angle_deg(3.0) for _ in range(4)])
    correction, stats = build_correction(times, fits, preds)
    assert correction is not None and stats["n_deadband"] == 4
    assert correction[0][-1] == times[-1]
    assert np.allclose(correction[1][-1], 0.0, atol=0.0)
    assert FIT_PRED_DEADBAND_DEG == 6.0


def test_deadband_merged_series_obeys_rate_cap():
    # Cap-after-merge pin (fails on the parent code, which capped
    # only the gated subsequence: the clamped 8 deg gated nodes
    # stepped to exact-zero deadband nodes in one stride dt, a
    # ~48 deg/s step against the 3 deg/s cap). Every merged
    # node-to-node step must obey the cap, in both directions across
    # deadband boundaries, while deadband nodes stay exact zero and
    # the gated/deadband counts are unchanged.
    dt = 10.0 / 59.94  # production tap stride
    angles = ([3.0] * 3 + [9.0] * 8 + [3.0] * 3 + [9.0] * 8
              + [3.0] * 2)
    times = np.arange(len(angles)) * dt
    pred = np.array([0.0, 1.0, 0.0])
    preds = np.tile(pred, (len(times), 1))
    fits = [_fit_at_angle_deg(a) for a in angles]
    correction, stats = build_correction(times, fits, preds)
    assert correction is not None and stats["applied"]
    assert stats["n_gated"] == 16 and stats["n_deadband"] == 8
    corr_t, corr_rv = correction
    assert np.allclose(corr_t, times)
    rates = (np.linalg.norm(np.diff(corr_rv, axis=0), axis=1)
             / np.diff(corr_t))
    assert rates.max() <= 3.0 + 1e-9, rates.max()
    deadband = np.array([a <= FIT_PRED_DEADBAND_DEG for a in angles])
    assert np.array_equal(corr_rv[deadband],
                          np.zeros((deadband.sum(), 3)))
    # The clamp still bounds gated magnitudes, and the cap ramps
    # toward the deadband zeros instead of zeroing the correction:
    # a run of 8 gated nodes between deadband zeros peaks above
    # 1.5 deg (cap travel over half the run).
    mags = np.linalg.norm(corr_rv[~deadband], axis=1)
    assert mags.max() <= 8.0 + 1e-9
    assert mags.max() > 1.5
    # Record magnitudes describe the applied series.
    assert stats["max_corr_deg"] == round(float(mags.max()), 3)


def test_blank_frames_degrade_to_zero_correction():
    times = np.arange(0, 5.01, 0.5)
    white = np.full((512, 1024), 235, np.uint8)
    fits = [fit_sphere_up(white) for _ in times]
    assert all(f is None for f in fits)
    preds = np.tile(np.array([0., 1., 0.]), (len(times), 1))
    correction, stats = build_correction(times, fits, preds)
    assert correction is None and not stats["applied"]
    pts = [ControlPoint(t=float(t), yaw=3.0, pitch=-20.0, roll=7.0)
           for t in times]
    out = apply_horizon_correction(pts, None, None, times, preds)
    assert [p.roll for p in out] == [p.roll for p in pts]


def test_flip_fits_rejected_wholesale():
    times = np.arange(0, 3.01, 0.5)
    pred = np.array([0., 1., 0.])
    # Planted pole 30 deg off prediction: a plane flip, must reject.
    flipped = np.array([np.sin(np.radians(30)), np.cos(np.radians(30)), 0.])
    fits = [fit_sphere_up(_synthetic_sphere(flipped, seed=5))
            for _ in times]
    assert all(f is not None for f in fits)
    correction, stats = build_correction(
        times, fits, np.tile(pred, (len(times), 1)))
    assert correction is None
    assert stats["rejects"].get("flip") == len(times)


def test_smooth_correction_clamp_and_rate_cap():
    t = np.arange(12) * (10.0 / 59.94)
    x = np.zeros((12, 3))
    x[6:] = [20.0, 0, 0]  # step far beyond clamp and rate cap
    y = smooth_correction(t, x)
    assert np.linalg.norm(y, axis=1).max() <= 8.0 + 1e-9
    rates = np.linalg.norm(np.diff(y, axis=0), axis=1) / np.diff(t)
    assert rates.max() <= 3.0 + 1e-9


def test_correction_skipped_when_up_would_cross_view_plane():
    # Predicted up along view forward; a large rotvec would rotate it
    # below the view plane (u_y <= 0.05): the point is left alone.
    pts = [ControlPoint(t=0.0, yaw=0.0, pitch=0.0, roll=4.0)]
    out = apply_horizon_correction(
        pts, np.array([0.0]), np.array([[85.0, 0, 0]]),
        np.array([0.0]), np.array([[0., 0., 1.]]))
    assert out[0].roll == 4.0


def test_predicted_up_series_identity_attitude():
    t_stamps = np.array([0.0, 10.0])
    q_w = np.array([[1., 0, 0, 0], [1., 0, 0, 0]])
    out = predicted_up_series([0.0, 5.0], t_stamps, q_w, [0., 2., 0.],
                              (1.0, 1.0, 1.0))
    assert np.allclose(out, [[0., 1., 0.], [0., 1., 0.]], atol=1e-9)


def _mask_fixture(ts):
    pts, preds = [], []
    for t in ts:
        slot, n_pred = _slot_and_pred(float(t))
        pts.append(ControlPoint(t=float(t), yaw=slot[0], pitch=slot[1],
                                roll=slot[2]))
        preds.append(n_pred)
    return pts, np.array(preds)


def test_coverage_mask_leaves_outside_bit_identical():
    # Rework pin (fails on the pre-mask code, which rewrote every
    # point): correction applies only inside coverage; outside --
    # and at the tapered edges -- points are the SAME objects with
    # unchanged rolls.
    ts = np.arange(0.0, 10.01, 1.0)
    pts, preds = _mask_fixture(ts)
    corr_t = ts.copy()
    corr_rv = np.tile(np.array([6.0, 0.0, 0.0]), (len(ts), 1))
    out = apply_horizon_correction(pts, corr_t, corr_rv, ts, preds,
                                   coverage=(3.0, 7.0), taper_s=0.5)
    for t, p, o in zip(ts, pts, out):
        if t < 3.0 or t > 7.0 or t in (3.0, 7.0):
            assert o is p, t
            assert o.roll == p.roll, t
    # Interior points really are corrected (the mask is not a no-op).
    assert out[5].roll != pts[5].roll


def test_correction_decays_past_last_fit_not_held():
    # Past the last gated fit the rotvec decays to zero over the
    # taper instead of holding the end value; at/after taper end
    # the point is untouched.
    corr_t = np.arange(0.0, 5.01, 0.5)
    corr_rv = np.tile(np.array([6.0, 0.0, 0.0]), (len(corr_t), 1))
    ts = np.array([5.0, 5.25, 5.5, 6.0])
    pts, preds = _mask_fixture(ts)
    out = apply_horizon_correction(pts, corr_t, corr_rv, ts, preds,
                                   coverage=(0.0, 10.0), taper_s=0.5)
    d_full = abs(out[0].roll - pts[0].roll)
    d_half = abs(out[1].roll - pts[1].roll)
    assert d_full > 0.0
    assert 0.0 < d_half < d_full
    assert out[2] is pts[2] and out[3] is pts[3]


def test_measure_and_correct_without_coverage_degrades():
    # No coverage interval -> lock off before any tap runs; the
    # original path object comes back unchanged.
    path = [ControlPoint(t=0.0, yaw=0.0, pitch=-10.0),
            ControlPoint(t=1.0, yaw=1.0, pitch=-11.0)]
    pred_up = (np.array([0.0, 1.0]),
               np.tile(np.array([0., 1., 0.]), (2, 1)))
    record, out = measure_and_correct(path, "a", "b", None, None, 60.0,
                                      1.0, pred_up=pred_up, coverage=None)
    assert out is path
    assert not record["applied"] and "coverage" in record["reason"]


def test_cli_horizon_lock_enabled_gate():
    from steadycut.steadycut import horizon_lock_enabled
    cov = (0.0, 15.0)
    assert horizon_lock_enabled(cov, "")
    assert horizon_lock_enabled(cov, "0")
    assert not horizon_lock_enabled(cov, "1")
    assert not horizon_lock_enabled(cov, "yes")
    assert not horizon_lock_enabled(None, "")
    assert not horizon_lock_enabled(None, "0")
    assert not horizon_lock_enabled(None, "1")


def test_render_dry_run_records_horizon_state(tmp_path):
    path = [ControlPoint(t=0.0, yaw=0.0, pitch=-10.0),
            ControlPoint(t=1.0, yaw=1.0, pitch=-11.0)]
    src = str(tmp_path / "nonexistent.insv")
    out = str(tmp_path / "o.mp4")
    render(src, out, path, dry_run=True, horizon_lock=True)
    assert render.horizon_record["reason"] == "dry run"
    render(src, out, path, dry_run=True, horizon_lock=True,
           dual_stream=False)
    assert render.horizon_record["reason"].startswith("legacy")
    render(src, out, path, dry_run=True)
    assert render.horizon_record["reason"] == "not requested"


def test_tap_graph_has_fps_stage_after_sphere_merge(tmp_path, monkeypatch):
    # Unit pin: the tap graph must carry the source-rate fps stage
    # between the sphere merge and the gray conversion. Without it,
    # framesync emits each maskedmerge frame twice (mask-track pts
    # are ms-quantized, lens pts are not), and the count-labelled tap
    # samples land on duplicated, lagging frames.
    import steadycut.render.stitch as stitch_mod
    monkeypatch.setattr(stitch_mod, "mask_path",
                        lambda *a, **k: tmp_path / "mask.png")
    fps = 60000 / 1001
    fg, _ = tap_filtergraph(StitchSpec(), (1.0, 1.0, 1.0), fps,
                            size=(180, 90))
    stage = "fps=%r,format=gray[s]" % float(fps)
    assert stage in fg
    assert fg.index("maskedmerge") < fg.index(stage) \
        < fg.index("format=gray[s]")
    assert "format=yuv444p[s]" not in fg


_ffmpeg_needed = pytest.mark.skipif(shutil.which("ffmpeg") is None,
                                    reason="ffmpeg required for tap graph")


@_ffmpeg_needed
def test_tap_frame_index_exactness_synthetic(tmp_path):
    # End-to-end pin (fails on the pre-fps graph: only the first two
    # outputs sit on the nominal grid, the rest are paired duplicates
    # lagging by up to two samples). Solid-gray lens frames encode
    # their media index k as gray 20+3k; the mask rides as an ffv1
    # .mkv track, whose 1/1000 timebase ms-quantizes its pts exactly
    # like the production mask track. Output j must be media frame
    # j*stride.
    n_frames, stride = 60, 5
    w, h = 180, 90
    fps = 60000 / 1001

    def _write(name, frames):
        p = tmp_path / name
        subprocess.run(
            ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo",
             "-pix_fmt", "gray", "-s", f"{w}x{h}", "-r", "60000/1001",
             "-i", "-", "-c:v", "ffv1", str(p)],
            input=frames, check=True, capture_output=True)
        return p

    lens_frames = b"".join(bytes([20 + 3 * k]) * (w * h)
                           for k in range(n_frames))
    lens_a = _write("lensA.mkv", lens_frames)
    lens_b = _write("lensB.mkv", lens_frames)
    mask = _write("mask.mkv", bytes([128]) * (w * h * n_frames))
    out = list(extract_tap_frames(lens_a, lens_b, StitchSpec(),
                                  (1.0, 1.0, 1.0), fps, 40,
                                  stride=stride, size=(w, h),
                                  mask_override=mask))
    n_in_window = n_frames // stride  # trailing EOF flush repeats
    # are outside the consumed window and not asserted here.
    assert len(out) >= n_in_window
    for j in range(n_in_window):
        k = int(round((float(np.median(out[j])) - 20) / 3))
        assert k == j * stride, (j, k)


def test_correction_changes_roll_only_never_yaw_pitch():
    # Framing pin: the horizon correction is roll-only by construction.
    # Interior points get a new roll; yaw, pitch and fov must stay
    # bit-identical at every point (a yaw/pitch leak here would move
    # the aim centre, not just level the horizon).
    ts = np.arange(0.0, 10.01, 1.0)
    pts, preds = _mask_fixture(ts)
    corr_t = ts.copy()
    corr_rv = np.tile(np.array([[3.0, -2.0, 4.0]]), (len(ts), 1))
    out = apply_horizon_correction(pts, corr_t, corr_rv, ts, preds,
                                   coverage=(0.0, 10.0), taper_s=0.5)
    for p, o in zip(pts, out):
        assert o.yaw == p.yaw and o.pitch == p.pitch and o.fov == p.fov
    assert out[5].roll != pts[5].roll  # interior point really corrected
