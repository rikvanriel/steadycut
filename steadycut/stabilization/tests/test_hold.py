"""Manual fixed-view hold: parse/validation, the per-window auto-fit
gates, the freeze property, and the pins that keep every non-hold
path from ever reading a gauge (there is no persisted gauge).

The gauge fixture below is a fitted (scales + improper mount) pair
exercising the hold-law mathematics; those pins hold for any
gauge. The auto-fit gate tests use a synthetic stub world (below)
whose registration residual is computed from the true gauge, so the
closed-loop gate can be exercised against a known-wrong gauge
through the same internal seam the pipeline uses.
"""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from steadycut.ingest.cameras.insta360_x4 import PROFILE as X4
from steadycut.ingest.cameras.profiles import AxisMap
from steadycut.render.reframe import ControlPoint
from steadycut.stabilization import hold as H
from steadycut.stabilization import hold_autofit as HAF
from steadycut.stabilization.hold import HoldGauge

AXIS = AxisMap(yaw=(1, -1), pitch=(2, -1), roll=(0, -1))

GAUGE = HoldGauge(
    scales=(-0.7803112275135312, 0.8629474248154608, 1.0426463087593265),
    mount=(
        (0.9549717930102648, 0.2465573073099399, -0.16504050644260576),
        (0.17011106095460954, 0.0007451112430016948, 0.9854246149503944),
        (-0.24308661315600466, 0.9691279270670657, 0.04123056491288413),
    ),
)


def _synthetic(window=(3.0, 15.0), n_imu_s=20.0):
    """Smooth synthetic gyro (raw columns) + wandering unheld slots."""
    t_imu = np.arange(0.0, n_imu_s, 0.005)
    gyro = np.zeros((len(t_imu), 3))
    # Raw columns for AXIS: col 0 roll, col 1 yaw, col 2 pitch.
    gyro[:, 2] = 30 * np.sin(2 * np.pi * 0.11 * t_imu) + 8 * np.sin(2 * np.pi * 0.7 * t_imu)
    gyro[:, 1] = 45 * np.sin(2 * np.pi * 0.07 * t_imu + 1.0) + 10 * np.sin(2 * np.pi * 0.3 * t_imu)
    gyro[:, 0] = 12 * np.sin(2 * np.pi * 0.13 * t_imu + 2.0)
    t_knots = np.arange(0.0, n_imu_s, 0.05)
    pre_hold_slots = np.column_stack([
        20 * np.sin(2 * np.pi * 0.05 * t_knots),
        -12 + 10 * np.sin(2 * np.pi * 0.09 * t_knots + 0.5),
        6 * np.sin(2 * np.pi * 0.21 * t_knots),
    ])
    points = [ControlPoint(t=float(t), yaw=float(y), pitch=float(p),
                           roll=float(r), fov=120.0)
              for t, (y, p, r) in zip(t_knots, pre_hold_slots)]
    return t_imu, gyro, t_knots, pre_hold_slots, points


def _delivered(sent, t_knots, t_imu, gyro):
    df = H.delta_f(t_imu, gyro, AXIS, GAUGE, 3.0)
    df_knots = df[H._sample_nearest(t_imu, t_knots)]
    psi = H.psi_f_from_sent(sent[:, 0], sent[:, 1], sent[:, 2])
    return H.delivered_f(psi, df_knots)


def _angle_from(mats, ref):
    q = H._mat_to_quat_batch(mats)
    q_ref = H._mat_to_quat_batch(np.asarray(ref)[None])[0]
    dots = np.clip(np.abs(q @ q_ref), 0.0, 1.0)
    return np.degrees(2 * np.arccos(dots))


# --- CLI segment parse + window validation -------------------------------

def test_parse_hold_valid():
    assert H.parse_hold("3:15") == (3.0, 15.0)
    assert H.parse_hold("0:0.5") == (0.0, 0.5)
    assert H.parse_hold(" 2 : 4 ") == (2.0, 4.0)


@pytest.mark.parametrize("text", ["", "3", "3:4:5", "a:b", "3:", ":4",
                                  "-1:4", "4:4", "5:3", "inf:4", "3:nan"])
def test_parse_hold_malformed(text):
    with pytest.raises(ValueError):
        H.parse_hold(text)


def test_validate_hold_window_within_render_window():
    assert H.validate_hold_window((0.0, 10.0), 10.0) == (0.0, 10.0)
    with pytest.raises(ValueError, match="outside the render window"):
        H.validate_hold_window((9.0, 11.0), 10.0)
    with pytest.raises(ValueError, match="outside the render window"):
        H.validate_hold_window((-1.0, 5.0), 10.0)


def test_hold_warn_threshold_is_strictly_over_15s():
    assert H.hold_warns((0.0, 15.0)) is False
    assert H.hold_warns((0.0, 14.999)) is False
    assert H.hold_warns((0.0, 15.001)) is True
    assert H.hold_warns((5.0, 21.0)) is True


def test_hold_min_length_is_10s():
    assert H.validate_hold_length((3.0, 13.0)) == (3.0, 13.0)
    with pytest.raises(ValueError, match="minimum"):
        H.validate_hold_length((3.0, 12.999))
    with pytest.raises(ValueError, match="minimum"):
        H.validate_hold_length((0.0, 5.0))


def test_cli_hold_refusals(capsys):
    from steadycut.steadycut import main
    cases = [
        (["f.insv", "--start", "54", "--dur", "10", "--hold", "9:11"],
         "outside the render window"),
        (["f.insv", "--start", "54", "--dur", "10", "--hold", "8:3"],
         "must be after START"),
        (["f.insv", "--start", "54", "--dur", "10", "--hold", "abc"],
         "not START:END"),
        (["f.insv", "--start", "54", "--dur", "10", "--hold=-1:3"],
         "negative"),
        (["f.insv", "--start", "54", "--dur", "10", "--hold", "1:3",
          "--image-only"], "needs the gyro path"),
        (["f.insv", "--start", "54", "--dur", "20", "--hold", "3:15"],
         "refuses the 2D pass"),
        (["f.insv", "--start", "54", "--dur", "10", "--hold", "1:3",
          "--no-2d"], "minimum"),
        (["f.insv", "--start", "54", "--dur", "10", "--hold", "1:3",
          "--subject-track", "s.json"], "conflicts with the aim tracks"),
        (["f.insv", "--start", "54", "--dur", "10", "--hold", "1:3",
          "--absolute-aim-track", "s.json"], "conflicts with the aim tracks"),
    ]
    for argv, needle in cases:
        capsys.readouterr()
        assert main(argv) == 2, argv
        assert needle in capsys.readouterr().out, argv


def test_cli_long_hold_warns_on_stderr(capsys):
    # The warning lands with window validation, before the camera gate
    # refuses the missing file: stderr carries it, the segment is not
    # capped (no refusal names the hold length).
    from steadycut.steadycut import main
    rc = main(["/nonexistent/clip.insv", "--start", "0", "--dur", "20",
               "--hold", "0:16", "--no-2d"])
    err = capsys.readouterr().err
    assert rc == 2  # camera gate: no such file
    assert "WARN hold segment 16s" in err
    assert "15s" in err


def test_hold_round_trips_through_the_job_envelope(tmp_path: Path):
    from steadycut.job import ENVELOPE_KEYS, apply_envelope, load_envelope, \
        write_envelope
    from steadycut.steadycut import build_parser

    assert "hold" in ENVELOPE_KEYS
    src = tmp_path / "f.insv"
    src.write_bytes(b"\x00" * 64)
    literal = build_parser().parse_args(
        [str(src), "--start", "54", "--dur", "16", "--hold", "3:15"])
    write_envelope(tmp_path / "j.json", dict(vars(literal)))
    argv = [str(src), "--start", "54", "--dur", "16",
            "--job", str(tmp_path / "j.json")]
    ns = build_parser().parse_args(argv)
    apply_envelope(ns, load_envelope(tmp_path / "j.json"), argv)
    assert ns.hold == literal.hold == "3:15"


# --- the ephemeral gauge ----------------------------------------------

def test_gauge_carries_only_scales_and_mount():
    d = GAUGE.to_dict()
    assert d["scales_pitch_yaw_roll"] == list(GAUGE.scales)
    assert d["mount_M_F"] == [list(r) for r in GAUGE.mount]
    assert set(d) == {"scales_pitch_yaw_roll", "mount_M_F"}


@pytest.mark.parametrize("scales,mount", [
    ((1.0, 1.0), ((1, 0, 0), (0, 1, 0), (0, 0, 1))),
    ((1.0, 1.0, float("inf")), ((1, 0, 0), (0, 1, 0), (0, 0, 1))),
    ((1.0, 1.0, 1.0), ((1, 0), (0, 1))),
])
def test_gauge_rejects_bad_shapes(scales, mount):
    with pytest.raises(ValueError):
        HoldGauge(scales=scales, mount=mount)


def test_no_camera_profile_carries_a_hold_gauge():
    # No persisted gauge anywhere: the profile model has no such field,
    # so identification cannot attach one and --hold cannot read one.
    assert not hasattr(X4, "hold_gauge")


def test_gauge_references_are_confined_to_the_hold_path():
    # Source-scan pin: outside tests, the gauge type may be named only
    # in the hold law and its auto-fit; the persisted-registry token
    # must not appear anywhere in production code.
    root = Path(__file__).resolve().parents[2]
    gauge_files, persisted_files = set(), set()
    for path in root.rglob("*.py"):
        if "__pycache__" in path.parts or "tests" in path.parts:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        rel = path.relative_to(root).as_posix()
        if "HoldGauge" in text:
            gauge_files.add(rel)
        if "hold_gauge" in text:
            persisted_files.add(rel)
    assert gauge_files <= {
        "stabilization/hold.py",
        "stabilization/hold_autofit.py",
    }
    assert persisted_files == set()


# --- renderer composition round-trips ------------------------------------

def test_psi_sent_quat_round_trips():
    yaw = np.array([10.0, -30.0, 170.0, 0.0])
    pitch = np.array([5.0, -12.0, 40.0, -89.0])
    roll = np.array([-3.0, 20.0, -80.0, 45.0])
    y2, p2, r2 = H.sent_from_psi_f(H.psi_f_from_sent(yaw, pitch, roll))
    np.testing.assert_allclose([y2, p2, r2], [yaw, pitch, roll], atol=1e-9)
    q = H.quat_from_sent(yaw, pitch, roll)
    y3, p3, r3 = H.sent_from_quat(q)
    np.testing.assert_allclose([y3, p3, r3], [yaw, pitch, roll], atol=1e-9)
    # Matrix <-> quat conversion round-trips through quat_to_mat exactly.
    from steadycut.stabilization.vqf_level import quat_to_mat
    mats = H.psi_f_from_sent(yaw, pitch, roll)
    np.testing.assert_allclose(quat_to_mat(H._mat_to_quat_batch(mats)), mats,
                               atol=1e-9)


# --- freeze property, blend endpoints, hold-off identity -----------------

def test_freeze_property_and_blend_endpoints():
    t_imu, gyro, t_knots, pre_hold_slots, points = _synthetic()
    out, info = H.apply_hold_to_points(points, t_imu, gyro, AXIS, GAUGE,
                                       (3.0, 15.0))
    w = info["weights"]
    # Trapezoid: 0 at the bounds, 1 a second inside them.
    at = lambda t: w[int(np.argmin(np.abs(t_knots - t)))]
    assert at(3.0) == 0.0 and at(4.0) == 1.0
    assert at(10.0) == 1.0 and at(14.0) == 1.0 and at(15.0) == 0.0
    assert at(2.0) == 0.0 and at(16.0) == 0.0
    # Blend endpoints match the unheld slots exactly (same objects).
    for t in (3.0, 15.0):
        i = int(np.argmin(np.abs(t_knots - t)))
        assert out[i] is points[i]
    # Every weight-0 point passes through as the same object; every
    # weight>0 point is replaced (fov/t preserved by replace()).
    assert all(out[i] is points[i] for i in range(len(points)) if w[i] == 0.0)
    assert all(out[i] is not points[i] for i in range(len(points)) if w[i] > 0.0)
    assert all(out[i].fov == points[i].fov and out[i].t == points[i].t
               for i in range(len(points)))
    # Pinned-composition delivered view is constant wherever w == 1.
    sent_out = np.array([[p.yaw, p.pitch, p.roll] for p in out], float)
    interior = w == 1.0
    delivered = _delivered(sent_out, t_knots, t_imu, gyro)
    err = _angle_from(delivered[interior], delivered[interior][0])
    assert float(err.max()) < 1e-4, f"delivered wandered {err.max()} deg"
    # Contrast: the unheld delivered view moves far more over the
    # same knots, so the freeze pin cannot pass vacuously.
    pre_hold_delivered = _delivered(pre_hold_slots, t_knots, t_imu, gyro)
    pre_hold_err = _angle_from(pre_hold_delivered[interior], pre_hold_delivered[interior][0])
    assert float(pre_hold_err.max()) > 10.0
    # The constant is the anchor: mean delivered view of the first 1 s.
    from steadycut.stabilization.vqf_level import quat_to_mat
    anchor_rot = quat_to_mat(info["anchor_delivered_quat"][None])[0]
    assert float(_angle_from(delivered[interior][:1], anchor_rot)[0]) < 1e-4


def test_short_segment_weight_peaks_below_one():
    t = np.arange(0.0, 6.0, 0.25)
    w = H.hold_weight(t, 2.0, 3.0)
    assert w[8] == 0.0 and w[-1] == 0.0        # t=2 and t=5 (outside/at end)
    assert float(w.max()) == pytest.approx(0.5)  # ramps cross at midpoint
    assert H.hold_weight(np.array([2.5]), 2.0, 3.0)[0] == pytest.approx(0.5)


def test_hold_without_anchor_knots_refuses():
    t_imu, gyro, _, _, _ = _synthetic()
    sparse_t = np.array([0.0, 2.0, 4.0])
    sparse_sent = np.zeros((3, 3))
    with pytest.raises(ValueError, match="no path knots"):
        H.hold_slot_quats(sparse_t, sparse_sent, t_imu, gyro, AXIS, GAUGE,
                          (0.5, 3.5))


def test_non_hold_builder_is_deterministic_without_any_gauge(monkeypatch):
    """Hold-off slots are built identically with no gauge in existence.

    The production gyro path is built twice on the same synthetic
    telemetry from a bare profile (which has no gauge field to read)
    and the two StabPaths must agree exactly.
    """
    from steadycut.core.pipeline import ClipSpec, build_gyro_path
    from steadycut.ingest import telemetry as T
    from steadycut.ingest.telemetry import Telemetry

    t = np.arange(0.0, 10.0, 0.001)
    gyro = np.zeros((len(t), 3))
    gyro[:, 1] = 8.0 * np.sin(2 * np.pi * 5.0 * t)
    gyro[:, 0] = 3.0 * np.sin(2 * np.pi * 3.0 * t)
    tele = Telemetry(time_s=t, gyro=gyro,
                     accel=np.tile([3.3, 8.71, 2.29], (len(t), 1)),
                     model="test")
    monkeypatch.setattr(T, "read_telemetry",
                        lambda path, profile=None: tele)

    def build(profile):
        spec = ClipSpec(source="synthetic.insv", start=0.0, duration=10.0,
                        framing_pitch=-12.0, profile=profile)
        path = build_gyro_path(spec, corner_hz=0.15)
        return [(p.t, p.yaw, p.pitch, p.roll, p.fov) for p in path]

    profile = replace(X4, axis_map=AXIS)
    first = build(profile)
    assert build(profile) == first
    assert len(first) > 0
    assert not hasattr(profile, "hold_gauge")


# --- auto-fit sampling plan + pure gates -------------------------------

def test_plan_samples_spacing_coverage_and_last2s():
    t_knots = np.arange(0.0, 20.0, 0.05)
    for window in [(3.0, 15.0), (0.0, 10.0), (2.0, 20.0)]:
        fit_idx, val_idx, fit_t, val_t = HAF.plan_samples(window, t_knots)
        assert len(fit_idx) >= 6
        assert len(fit_idx) + len(val_idx) >= 8
        assert len(val_idx) >= 2
        spacings = np.diff(fit_t)
        assert np.all(spacings >= 1.4) and np.all(spacings <= 2.1), spacings
        assert max(val_t) >= window[1] - 2.0
        assert not (set(fit_idx) & set(val_idx))
        # validation interleaves the fit span, not appended past it
        assert min(val_t) < max(fit_t)


def test_gate_coverage_refuses_bad_locks():
    with pytest.raises(HAF.HoldRefusal, match="coverage"):
        HAF.gate_coverage(3, 9)
    with pytest.raises(HAF.HoldRefusal, match="coverage"):
        HAF.gate_coverage(6, 7)
    HAF.gate_coverage(6, 8)


def test_gate_excitation_refuses_quiet_segment():
    with pytest.raises(HAF.HoldRefusal, match="excitation"):
        HAF.gate_excitation([3.0, 4.0, 2.0])
    assert HAF.gate_excitation([10.0, 15.0, 8.0]) == 33.0


def test_gate_fit_residual_refuses():
    with pytest.raises(HAF.HoldRefusal, match="fit residual"):
        HAF.gate_fit_residuals([0.4, 3.5])
    assert HAF.gate_fit_residuals([0.4, 2.9]) == pytest.approx(2.9)


def test_gate_closed_loop_refuses_residual_and_bad_lock():
    HAF.gate_closed_loop([(5.0, 1.0, 900), (14.0, 4.9, 300)])
    with pytest.raises(HAF.HoldRefusal, match="closed loop"):
        HAF.gate_closed_loop([(5.0, 5.1, 900)])
    with pytest.raises(HAF.HoldRefusal, match="closed loop"):
        HAF.gate_closed_loop([(5.0, 0.2, 100)])
    with pytest.raises(HAF.HoldRefusal, match="closed loop"):
        HAF.gate_closed_loop([(5.0, None, 0)])


# --- stub world: perfect registration against a known true gauge ------
#
# still_fn writes the (time, sent slot) it was asked to render as the
# still's content; register_fn computes the exact Kabsch-style
# correction from the true gauge's DELTA_F, so s* measurement, fitting
# and the closed-loop check all run end to end with no renderer. The
# delivered view of a still at time t with slot s is Psi_F(s) @ W(t)
# with W the true gauge's DELTA_F referenced to the segment start.

def _stub_world(t_imu, gyro, true_gauge=GAUGE, window=(3.0, 15.0)):
    import json as _json

    df = H.delta_f(t_imu, gyro, AXIS, true_gauge, window[0])

    def w_at(t):
        return df[H._sample_nearest(t_imu, np.array([t]))[0]]

    def still_fn(rel_t, sent, dest):
        Path(dest).write_text(_json.dumps(
            {"t": float(rel_t), "sent": [float(a) for a in sent]}))

    def register_fn(cur_png, anc_png):
        cur = _json.loads(Path(cur_png).read_text())
        anc = _json.loads(Path(anc_png).read_text())
        psi_star = HAF._psi_of_sent(anc["sent"]) @ w_at(anc["t"]) @ w_at(cur["t"]).T
        y, p, r = H.sent_from_psi_f(psi_star[None])
        s_star_q = H.quat_from_sent(y, p, r)[0]
        s_cur_q = H.quat_from_sent(*[np.array([a]) for a in cur["sent"]])
        s_cur_q = np.asarray(s_cur_q, float)[0]
        from steadycut.stabilization import orientation as _O
        rel_q = _O._mul(s_star_q[None], _O._conj(s_cur_q[None]))
        from steadycut.stabilization.vqf_level import quat_to_mat as _q2m
        r_slot = _q2m(_O._normalise(rel_q))[0]
        return HAF._CMAT @ r_slot @ HAF._CMAT.T, 999, 999

    return still_fn, register_fn


def _autofit_args():
    t_imu, gyro, _t_knots, _pre_hold_slots, points = _synthetic()
    return t_imu, gyro, points


def test_autofit_recovers_gauge_and_certs_it():
    t_imu, gyro, points = _autofit_args()
    still_fn, register_fn = _stub_world(t_imu, gyro)
    held, cert, gauge = HAF.fit_and_validate_hold(
        "synthetic.insv", lens=None, render_start=0.0, points=points,
        t_imu=t_imu, gyro=gyro, axis_map=AXIS, window=(3.0, 15.0),
        still_fn=still_fn, register_fn=register_fn)
    # the fitted gauge explains the stub world's targets
    assert cert["autofit"]["fit_residual_max_deg"] < 0.5
    assert cert["autofit"]["excitation_deg"] > 30.0
    assert len(cert["autofit"]["fit_times_s"]) >= 6
    assert len(cert["autofit"]["validation_times_s"]) >= 2
    assert all(v["residual_deg"] < HAF.CLOSED_LOOP_T_DEG
               for v in cert["autofit"]["validation"])
    # certificate carries the ephemeral gauge and only that
    assert set(cert["autofit"]["gauge"]) == {"scales_pitch_yaw_roll", "mount_M_F"}
    assert cert["autofit"]["still_count"] >= 8
    assert cert["autofit"]["fit_validate_s"] >= 0.0
    assert "loo_residuals_deg" in cert["autofit"]
    assert cert["start_s"] == 3.0 and cert["end_s"] == 15.0
    # held slots differ inside the segment, unheld outside it
    pre_hold_sent = np.array([[p.yaw, p.pitch, p.roll] for p in points])
    sent_held = np.array([[p.yaw, p.pitch, p.roll] for p in held])
    t_knots = np.array([p.t for p in points])
    outside = (t_knots <= 3.0) | (t_knots >= 15.0)
    assert np.allclose(sent_held[outside], pre_hold_sent[outside])
    assert not np.allclose(sent_held[~outside], pre_hold_sent[~outside])


def test_negative_control_wrong_gauge_refused_by_closed_loop():
    # Inject a wrong gauge (identity mount, unit scales) through the
    # internal seam: the fit gates see the same measured targets, so
    # only the closed-loop gate can refuse -- and it must.
    t_imu, gyro, points = _autofit_args()
    still_fn, register_fn = _stub_world(t_imu, gyro)
    wrong = HoldGauge(scales=(1.0, 1.0, 1.0),
                      mount=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)))
    with pytest.raises(HAF.HoldRefusal, match="closed loop"):
        HAF.fit_and_validate_hold(
            "synthetic.insv", lens=None, render_start=0.0, points=points,
            t_imu=t_imu, gyro=gyro, axis_map=AXIS, window=(3.0, 15.0),
            gauge_override=wrong,
            still_fn=still_fn, register_fn=register_fn)


def test_autofit_refuses_when_registration_never_locks():
    t_imu, gyro, points = _autofit_args()

    def still_fn(rel_t, sent, dest):
        Path(dest).write_text("{}")

    def register_fn(cur_png, anc_png):
        return None, 12, 12

    with pytest.raises(HAF.HoldRefusal, match="coverage"):
        HAF.fit_and_validate_hold(
            "synthetic.insv", lens=None, render_start=0.0, points=points,
            t_imu=t_imu, gyro=gyro, axis_map=AXIS, window=(3.0, 15.0),
            still_fn=still_fn, register_fn=register_fn)
