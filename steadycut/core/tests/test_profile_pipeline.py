"""End-to-end combination: profile -> ClipSpec -> gyro path -> command file.

The camera profile must actually steer the numeric path: with a permuted axis
map the same telemetry lands in DIFFERENT correction channels. That is the
property that makes a second camera's calibration pure data.
"""
from dataclasses import replace

import numpy as np
import pytest

from steadycut.ingest.cameras.insta360_x4 import PROFILE as X4
from steadycut.ingest.cameras.profiles import AxisMap

# A profile as the registry hands it over: the model profile with the measured
# axis map for this body attached. The map is no longer a source-tree default,
# so a test that exercises the path must supply one.
X4M = replace(X4, axis_map=AxisMap(yaw=(1, -1), pitch=(2, -1), roll=(0, -1)))
from steadycut.ingest.telemetry import Telemetry
from steadycut.core.pipeline import (
    ClipSpec, build_gyro_path, compose_slots, gyro_pitch_per_frame)
from steadycut.render.reframe import build_command_file


def _telemetry(n_s=10.0, rate=1000.0) -> Telemetry:
    """Yaw-rate shake in column 1, a weaker signal in column 0 (the X4's
    yaw and roll columns); column 2 silent."""
    t = np.arange(0.0, n_s, 1.0 / rate)
    gyro = np.zeros((len(t), 3))
    gyro[:, 1] = 8.0 * np.sin(2 * np.pi * 5.0 * t)
    gyro[:, 0] = 3.0 * np.sin(2 * np.pi * 3.0 * t)
    accel = np.tile([3.3, 8.71, 2.29], (len(t), 1))
    return Telemetry(time_s=t, gyro=gyro, accel=accel, model="test")


def _patch_telemetry(monkeypatch):
    import steadycut.ingest.telemetry as T
    monkeypatch.setattr(T, "read_telemetry",
                        lambda path, profile=None: _telemetry())


def _patch_telemetry_zero(monkeypatch):
    """Zero-gyro telemetry: the correction rotation is identity, so a
    stubbed leveller up vector IS the view up vector and the composed
    slot rotation is known exactly."""
    import steadycut.ingest.telemetry as T

    def tele():
        base = _telemetry()
        return Telemetry(time_s=base.time_s,
                         gyro=np.zeros_like(base.gyro),
                         accel=base.accel, model="test")
    monkeypatch.setattr(T, "read_telemetry",
                        lambda path, profile=None: tele())


def _tilt_up(pitch_deg=4.0, roll_deg=10.0):
    """Unit up vector (integrated axes) with the given view tilts."""
    p, r = np.radians(pitch_deg), np.radians(roll_deg)
    return np.array([-np.sin(r) * np.cos(p), np.cos(r) * np.cos(p),
                     np.sin(p)])


STUB_TILT_PITCH = 4.0
STUB_TILT_ROLL = 10.0


def _expected_lambda():
    """Lambda for the stub's constant view tilts (C = I, so the
    view-side and body-side slots coincide): the conjugate of
    the shortest arc from the tilted up to vertical, built here
    axis-by-axis, independent of the builder's helper."""
    from steadycut.stabilization import orientation as O
    v = _tilt_up(STUB_TILT_PITCH, STUB_TILT_ROLL)
    axis = np.cross(v, [0.0, 1.0, 0.0])
    angle = float(np.arccos(np.clip(v[1], -1.0, 1.0)))
    arc = O.from_rotvec((axis / np.linalg.norm(axis) * angle)[None, :])
    return O._conj(arc)[0]


def _slot_quat(p):
    from steadycut.stabilization import orientation as O
    return O._zxy_to_quat(np.radians(-p.yaw), np.radians(p.pitch),
                          np.radians(p.roll))


def _geodesic(a, b):
    from steadycut.stabilization import orientation as O
    return float(np.degrees(np.linalg.norm(
        O.to_rotvec(O.relative(np.asarray(a)[None, :],
                               np.asarray(b)[None, :])), axis=-1)[0]))


def _level_spec():
    return ClipSpec(source="fake.insv", start=1.0, duration=2.0,
                    framing_pitch=-12.0, profile=X4M)


def _patch_level_shifts(monkeypatch, start, *, refused=False, seen=None,
                        degraded=False, raises=None):
    """Stub the VQF leveller with a constant tilted up vector.

    The unsmoothed up is constant in body axes at the stub tilts
    (pitch 4 deg, roll 10 deg), so with a zero-gyro correction the
    view tilts are those constants, smoothing changes nothing, and
    the composed slot rotation is _expected_lambda() exactly. The
    returned shifts keep a linear-in-time shape (the builder
    does not read them; they pin that the stub matches the
    leveller's return shape plus detail).

    degraded stubs the shipped constant-hold case (turn-majority
    with unbridged spans); raises stubs a leveller that fails
    outright, which the builder must turn into a refusal.
    """
    def fake(t, gyro, accel, axis_map, sel=None, settled_tau_s=None):
        if raises is not None:
            raise raises
        tt = np.asarray(t, float)
        if seen is not None:
            seen["t"] = tt
            seen["sel"] = (None if sel is None
                           else np.asarray(sel, bool))
            seen["settled_tau_s"] = settled_tau_s
        rel = tt - start
        if refused:
            info = {"refused": "stubbed refusal", "turn_frac": 0.9}
            return rel.copy(), 0.5 * rel, info, None
        info = {"shift_p95": 2.5, "turn_frac": 0.25, "n_turns": 0,
                "n_bridged": 0, "n_unbridged": 0, "pitch_p95": 1.0,
                "raw_p95": 1.0, "rest_frac": 0.0,
                # The leveller reports the effective settled
                # roll tau it used: the tau the builder handed
                # in, overridden to 3.0 on a degraded window
                # (whose smoothing never takes the settled tau).
                "roll_tau_settled_s": (
                    3.0 if degraded or settled_tau_s is None
                    else settled_tau_s)}
        if degraded:
            info["turn_frac"] = 0.85
            info["n_unbridged"] = 1
            info["degraded"] = True
        tau = (3.0 if degraded or settled_tau_s is None
               else settled_tau_s)
        detail = {"up": np.tile(_tilt_up(STUB_TILT_PITCH,
                                         STUB_TILT_ROLL),
                                (len(tt), 1)),
                  "valid": np.ones(len(tt), bool),
                  "bridged": np.zeros(len(tt), bool),
                  "frozen": np.zeros(len(tt), bool),
                  "spans": [], "bridged_spans": [],
                  "roll_tau": np.full(len(tt), tau)}
        return rel.copy(), 0.5 * rel, info, detail

    monkeypatch.setattr(
        "steadycut.stabilization.vqf_level.level_shifts_with_up", fake)


def test_profile_path_and_commands_agree(monkeypatch) -> None:
    _patch_telemetry(monkeypatch)
    spec = ClipSpec(source="fake.insv", start=1.0, duration=2.0,
                    framing_pitch=-12.0, profile=X4M)
    pts = build_gyro_path(spec)
    assert len(pts) > 10
    # The StabPath carries the correction only (the pitch column is
    # silent in this telemetry, so its median sits at zero); composing
    # with the framing pitch gives the slots the renderer consumes.
    median_corr_pitch = float(np.median([p.pitch for p in pts]))
    assert abs(median_corr_pitch) < 2.0
    pts = compose_slots(pts, spec.framing_pitch)
    # Composed pitch carries the framing offset; the correction itself
    # rides yaw.
    median_pitch = float(np.median([p.pitch for p in pts]))
    assert abs(median_pitch - (-12.0)) < 2.0
    exc_yaw = max(abs(p.yaw) for p in pts)
    exc_pitch = max(abs(p.pitch + 12.0) for p in pts)
    assert exc_yaw > exc_pitch
    # And the path converts to a real sendcmd file.
    txt = build_command_file(pts, fps=30.0)
    assert "v360@view yaw" in txt and "v360@view h_fov" in txt


def test_stab_path_carries_the_correction_without_the_framing_pitch(
        monkeypatch) -> None:
    """build_gyro_path returns corrections; framing pitch composes in.

    With a nonzero framing pitch on the spec, the StabPath pitch must
    still be the bare correction (median ~0 on this silent pitch
    column, not ~-12), and compose_slots must add the framing pitch
    exactly once, changing no other slot. This fails on a builder that
    still folds the framing pitch in: its StabPath median reads -12.
    """
    from steadycut.stabilization.path import StabPath
    _patch_telemetry(monkeypatch)
    spec = ClipSpec(source="fake.insv", start=1.0, duration=2.0,
                    framing_pitch=-12.0, profile=X4M)
    stab = build_gyro_path(spec)
    assert isinstance(stab, StabPath)
    assert abs(float(np.median([p.pitch for p in stab]))) < 2.0
    slots = compose_slots(stab, spec.framing_pitch)
    assert len(slots) == len(stab)
    for s, q in zip(slots, stab):
        assert s.t == q.t and s.yaw == q.yaw and s.roll == q.roll
        assert s.fov == q.fov
        assert s.pitch == q.pitch + spec.framing_pitch


def test_world_gate_sel_scopes_to_delivery_in_builder(monkeypatch) -> None:
    """The builder scopes the world gate to the delivery samples.

    The +-15 s run reaches 1 s before and 7 s after the 2 s clip in
    the stub telemetry (clip at 1..3 s of a 10 s, 1000 Hz stream);
    the captured sel must select exactly relative times [0, 2):
    sample 1000 (t_rel 0) in, 3000 (t_rel 2) out, so padding votes
    neither way on the gate median. Fails on a builder that drops
    the sel argument (the gate then medians over every sample).
    """
    _patch_telemetry(monkeypatch)
    seen = {}

    def fake(t, gyro, accel, axis_map, psi_tau_s, pitch_tau_s,
             roll_tau_s, holder=(35.0, 10.0, 30.0), gate_deg=8.0,
             sel=None):
        tt = np.asarray(t, float)
        seen["t"] = tt
        seen["sel"] = None if sel is None else np.asarray(sel, bool)
        zeros = np.zeros(len(tt))
        return (zeros, zeros.copy(), zeros.copy()), {"gate_med_deg": 0.0}

    monkeypatch.setattr(
        "steadycut.core.pipeline.correction_world_axes", fake)
    spec = ClipSpec(source="fake.insv", start=1.0, duration=2.0,
                    framing_pitch=-12.0, profile=X4M)
    info = {}
    build_gyro_path(spec, pitch_tau_s=1.0 / (2 * np.pi * 0.02),
                    out_info=info)
    sel = seen["sel"]
    assert sel is not None
    assert len(sel) == len(seen["t"]) == 10000
    assert sel.sum() == 2000
    assert not sel[999] and sel[1000] and sel[2999] and not sel[3000]
    assert "refused" not in info["world_path"]


def test_level_vqf_applies_inside_the_builder(monkeypatch) -> None:
    """The builder composes levelling into the correction (backend flag).

    With zero gyro the correction is identity and the stub up is a
    constant tilt, so the composed slot rotation must be the
    levelling arc exactly: the up in the new view (conj(slot)
    applied to the body up) is vertical, the path is marked
    pitch_is_levelled so compose_slots adds no framing pitch, and
    the certificate roll_mode reads composed(add-tau) at the
    default corner 0.15 Hz (faster than the tau-3 corner
    1/(2*pi*3) ~= 0.053 Hz, so the leveller is handed tau 3).
    Deleting the builder's compose fails every assertion here;
    composing in the wrong order fails the vertical check.
    """
    _patch_telemetry_zero(monkeypatch)
    spec = _level_spec()
    _patch_level_shifts(monkeypatch, spec.start)
    base = build_gyro_path(spec)
    info: dict = {}
    stab = build_gyro_path(spec, corner_hz=0.15, level_vqf=True,
                           out_info=info)
    assert stab.pitch_is_levelled
    assert info["level_vqf"]["applied"] is True
    assert info["level_vqf"]["roll_mode"] == "composed(add-tau)"
    assert info["level_vqf"]["info"]["shift_p95"] == 2.5
    assert info["level_vqf"]["info"]["roll_tau_settled_s"] == 3.0
    assert len(stab) == len(base)
    from steadycut.core.pipeline import _apply_quat
    from steadycut.stabilization import orientation as O
    lam = _expected_lambda()
    up = _tilt_up()
    for p in stab:
        assert _geodesic(_slot_quat(p), lam) < 1e-9
        new_up = _apply_quat(O._conj(_slot_quat(p))[None, :], up[None, :])[0]
        assert np.max(np.abs(new_up - [0.0, 1.0, 0.0])) < 1e-9
    slots = compose_slots(stab, spec.framing_pitch)
    for s, p in zip(slots, stab):
        assert s.pitch == p.pitch  # framing pitch discarded, exactly
        assert s.roll == p.roll


def test_level_slot_composes_on_view_side_for_any_correction() -> None:
    """View-side composition pin: slot == Lambda * C at arbitrary C.

    Arbitrary correction rotations with a body up chosen so the
    gravity up in the unlevelled view (conj(C) applied to it)
    has constant tilts. The builder's helper must return
    Lambda * C with Lambda = conj(A), A the shortest arc from
    that constant view up to (0, 1, 0) -- equivalently
    M^-1 * A * M * C with M the Ry(180) convention rotation
    diag(-1, 1, -1) (its conjugation negates the arc's
    horizontal axis) -- and that slot must sit a median > 1 deg
    from the body-side composition C * Lambda, so the side
    cannot drift silently. The C * Lambda form fails the
    Lambda * C equality by that same separation.
    """
    from steadycut.core.pipeline import _apply_quat, _level_slot_q
    from steadycut.stabilization import orientation as O
    rng = np.random.default_rng(7)
    n = 2000
    t = np.arange(n) / 1000.0
    corr = O._normalise(O.from_rotvec(rng.normal(scale=0.3,
                                                 size=(n, 3))))
    v_des = _tilt_up(5.0, 20.0)
    # Body up whose view up (conj(C) applied to it) is the
    # constant tilt:
    up = _apply_quat(corr, np.tile(v_des, (n, 1)))
    slot = _level_slot_q(corr, t, up, np.ones(n, bool), [],
                         np.full(n, 0.5))
    axis = np.cross(v_des, [0.0, 1.0, 0.0])
    angle = float(np.arccos(np.clip(v_des[1], -1.0, 1.0)))
    arc = O.from_rotvec((axis / np.linalg.norm(axis) * angle)[None, :])[0]
    lam = O._conj(arc[None, :])[0]
    expected = O._mul(np.tile(lam, (n, 1)), corr)
    body_side = O._mul(corr, np.tile(lam, (n, 1)))
    m_q = np.array([0.0, 0.0, 1.0, 0.0])
    expected_m = O._mul(
        O._mul(np.tile(O._conj(m_q[None, :])[0], (n, 1)),
               np.tile(arc, (n, 1))),
        O._mul(np.tile(m_q, (n, 1)), corr))
    separations = []
    for i in range(n):
        assert _geodesic(slot[i], expected[i]) < 1e-9
        assert _geodesic(slot[i], expected_m[i]) < 1e-9
        separations.append(_geodesic(slot[i], body_side[i]))
    assert float(np.median(separations)) > 1.0


def test_level_slot_delivered_view_up_vertical_at_large_c() -> None:
    """Verticality pin at nonzero C: delivered view up vertical.

    Large arbitrary corrections C (median about 90 deg) with a
    body up chosen so the smoothed view up (conj(C) applied to
    it) is the constant tilt _tilt_up(5, 20). The delivered view
    rotation is C * conj(slot) -- q_raw * conj(slot) at trend
    identity -- and carrying the smoothed view up through it
    must land on (0, 1, 0) to the 1e-9 class for the view-side
    slot Lambda * C. The body-side slot C * Lambda misses by
    degrees at these C (median tilt > 1 deg, asserted below), so
    composing on the wrong side fails this even though it levels
    a still at fixed C.
    """
    from steadycut.core.pipeline import _apply_quat, _level_slot_q
    from steadycut.stabilization import orientation as O
    rng = np.random.default_rng(11)
    n = 500
    t = np.arange(n) / 1000.0
    corr = O._normalise(O.from_rotvec(rng.normal(scale=1.0,
                                                 size=(n, 3))))
    angles = np.degrees(np.linalg.norm(O.to_rotvec(corr), axis=1))
    assert float(np.median(angles)) > 45.0
    v_des = _tilt_up(5.0, 20.0)
    up = _apply_quat(corr, np.tile(v_des, (n, 1)))
    slot = _level_slot_q(corr, t, up, np.ones(n, bool), [],
                         np.full(n, 0.5))
    v_tile = np.tile(v_des, (n, 1))
    delivered = _apply_quat(O._mul(corr, O._conj(slot)), v_tile)
    err = np.max(np.abs(delivered - np.array([0.0, 1.0, 0.0])),
                 axis=1)
    assert float(err.max()) < 1e-9
    axis = np.cross(v_des, [0.0, 1.0, 0.0])
    angle = float(np.arccos(np.clip(v_des[1], -1.0, 1.0)))
    arc = O.from_rotvec((axis / np.linalg.norm(axis)
                         * angle)[None, :])[0]
    lam = O._conj(arc[None, :])[0]
    body_side = O._mul(corr, np.tile(lam, (n, 1)))
    delivered_f2 = _apply_quat(O._mul(corr, O._conj(body_side)),
                               v_tile)
    tilt_f2 = np.degrees(np.arccos(
        np.clip(delivered_f2[:, 1], -1.0, 1.0)))
    assert float(np.median(tilt_f2)) > 1.0


@pytest.mark.parametrize("corner,mode,settled_tau_s", [
    # 0.02 Hz (the ski policy corner) and just under the tau-3
    # corner 1/(2*pi*3) ~= 0.053 Hz: the former-replacement windows.
    # The leveller is handed the adaptive settled tau 0.5 s (it
    # reports that effective tau back) and the certificate records
    # the composed form.
    (0.02, "composed(replace-tau)", 0.5),
    (0.05, "composed(replace-tau)", 0.5),
    # 0.15 Hz (the mtb, mtb_travel and ground corners) is faster
    # than the tau-3 corner: the leveller is handed tau 3. A ski
    # window with --corner 0.15 lands here too: the effective
    # corner, not the policy name, decides.
    (0.15, "composed(add-tau)", 3.0),
    # Above the threshold only as an explicit --corner override
    # (no policy corner sits there): add-tau at tau 3.
    (0.30, "composed(add-tau)", 3.0),
    (0.40, "composed(add-tau)", 3.0),
])
def test_level_vqf_roll_mode_follows_the_builder_corner(
        monkeypatch, corner, mode, settled_tau_s) -> None:
    """Certificate roll_mode and handed-in settled tau, keyed on corner_hz.

    The threshold is the tau-3 corner 1/(2*pi*LEVEL_TAU_S): the
    CLI resolves the effective corner (explicit --corner wins
    over the policy corner) and passes it as corner_hz, so this
    predicate is the whole settled-tau decision. The composed
    slot rotation is the levelling arc at every corner (zero
    gyro, constant stub tilt): the mode changes only the tau it selects,
    not the slot formula.
    """
    _patch_telemetry_zero(monkeypatch)
    spec = _level_spec()
    seen: dict = {}
    _patch_level_shifts(monkeypatch, spec.start, seen=seen)
    info: dict = {}
    stab = build_gyro_path(spec, corner_hz=corner, level_vqf=True,
                           out_info=info)
    assert info["level_vqf"]["roll_mode"] == mode
    assert seen["settled_tau_s"] == settled_tau_s
    assert info["level_vqf"]["info"]["roll_tau_settled_s"] == settled_tau_s
    lam = _expected_lambda()
    for pt in stab:
        assert _geodesic(_slot_quat(pt), lam) < 1e-9

def test_level_vqf_pitch_is_bare_and_depression_rides_the_aim_pitch(
        monkeypatch) -> None:
    """The builder stores the levelled pitch bare; depression is framing.

    StabPath pitch is the composed slot pitch exactly (the encode
    of the levelling arc at zero gyro). The framing pitch (-12
    here) still contributes nothing on a levelled path, and a
    requested depression lands on the Aim pitch in projection:
    composed slot pitch minus levelled pitch is the depression at
    every point. With no depression the composed pitch is the
    levelled pitch unchanged.
    """
    from steadycut.framing.aim import build_aim, compose
    from steadycut.stabilization import orientation as O
    _patch_telemetry_zero(monkeypatch)
    spec = _level_spec()
    _patch_level_shifts(monkeypatch, spec.start)
    stab = build_gyro_path(spec, level_vqf=True)
    e = O.to_euler_zxy(_expected_lambda()[None, :])[0]
    for pt in stab:
        assert pt.pitch == pytest.approx(float(e[1]), abs=1e-9)
    slots = compose_slots(stab, spec.framing_pitch)
    assert [s.pitch for s in slots] == [pt.pitch for pt in stab]
    depressed = compose(
        build_aim(stab, spec.framing_pitch, pitch_depression=-5.0), stab)
    for s, pt in zip(depressed, stab):
        assert s.pitch == pytest.approx(pt.pitch - 5.0, abs=1e-9)


def test_level_vqf_reads_the_wide_context(monkeypatch) -> None:
    """The leveller gets +-60s of IMU, sel scoped to the delivery window.

    The correction path masks to +-15s; feeding the leveller that
    mask (or resampling onto its clock) changes its output, which the
    exact slot goldens pin on real footage. Here the stub records
    what it was handed: wide stamps from start-60 to start+duration
    +60, with sel selecting exactly [start, start+duration).
    """
    import steadycut.ingest.telemetry as T
    t = np.arange(2000) * 0.1
    tele = Telemetry(time_s=t, gyro=np.zeros((len(t), 3)),
                     accel=np.tile([3.3, 8.71, 2.29], (len(t), 1)),
                     model="test")
    monkeypatch.setattr(T, "read_telemetry",
                        lambda path, profile=None: tele)
    seen: dict = {}
    _patch_level_shifts(monkeypatch, 100.0, seen=seen)
    spec = ClipSpec(source="fake.insv", start=100.0, duration=2.0,
                    framing_pitch=-12.0, profile=X4M)
    build_gyro_path(spec, level_vqf=True)
    wt = seen["t"]
    assert wt[0] == pytest.approx(40.0, abs=0.2)
    assert wt[-1] == pytest.approx(161.9, abs=0.2)
    sel_t = wt[seen["sel"]]
    assert sel_t.min() >= 100.0 and sel_t.max() < 102.0


def _static_shift_expected(spec) -> float:
    from steadycut.stabilization.level import measure_shift
    return measure_shift(_telemetry(), spec.start, spec.duration,
                         X4M.axis_map)["shift_deg"]


def test_static_level_applies_inside_the_builder(monkeypatch) -> None:
    """static_level composes the measured roll rotation; pitch bare.

    At zero gyro the composed slot rotation is exactly
    R_roll(shift) about the roll axis, pitch_is_levelled stays
    False, and compose_slots still adds the framing pitch.
    """
    from steadycut.stabilization import orientation as O
    _patch_telemetry_zero(monkeypatch)
    spec = _level_spec()
    base = build_gyro_path(spec)
    info: dict = {}
    stab = build_gyro_path(spec, static_level=True, out_info=info)
    shift = _static_shift_expected(spec)
    assert abs(shift) > 1.0  # the synthetic accel really is tilted
    assert not stab.pitch_is_levelled
    assert info["level"]["shift_deg"] == shift
    lam = O.from_rotvec(np.array([[0.0, 0.0, np.radians(shift)]]))[0]
    for pt, b in zip(stab, base):
        assert pt.t == b.t
        assert _geodesic(_slot_quat(pt),
                         O._mul(lam[None, :],
                                _slot_quat(b)[None, :])[0]) < 1e-9
    slots = compose_slots(stab, spec.framing_pitch)
    assert [s.pitch for s in slots] == pytest.approx(
        [b.pitch + spec.framing_pitch for b in base])


def test_static_level_composes_on_view_side_at_large_correction(
        monkeypatch) -> None:
    """Static fallback is view-side (left) at non-zero correction.

    Zero-gyro tests cannot tell Rz(shift) * C from C * Rz(shift);
    with the shaking telemetry the base slot is a non-trivial
    rotation per point, the two sides separate (median > 0.01
    deg here), and only the left form matches the builder to
    1e-9. The body-side form fails that equality by the
    separation, so the side is pinned where it matters.
    """
    from steadycut.stabilization import orientation as O
    _patch_telemetry(monkeypatch)
    spec = _level_spec()
    base = build_gyro_path(spec)
    stab = build_gyro_path(spec, static_level=True)
    shift = _static_shift_expected(spec)
    lam = O.from_rotvec(np.array([[0.0, 0.0, np.radians(shift)]]))[0]
    separations = []
    for pt, b in zip(stab, base):
        left = O._mul(lam[None, :], _slot_quat(b)[None, :])[0]
        right = O._mul(_slot_quat(b)[None, :], lam[None, :])[0]
        assert _geodesic(_slot_quat(pt), left) < 1e-9
        separations.append(_geodesic(left, right))
    assert float(np.median(separations)) > 0.01


def test_refused_level_vqf_falls_back_to_the_static_shift(
        monkeypatch) -> None:
    """A refused VQF backend leaves pitch bare and runs the static shift.

    The requested depression drops with the refused pitch (the Aim
    refuses to carry it on an unleveled path; the caller records
    the drop from the same info); the rolls carry the composed
    static rotation instead of the VQF one. Without static_level
    a refusal is bit-identical to the no-level path.

    The stubbed refusal stands for a hard refusal (inverted, no
    anchor, or a VQF failure): a turn-majority window with
    unbridged spans do not refuse; the window ships degraded -- pinned
    by test_degraded_level_vqf_still_applies_inside_the_builder.
    """
    from steadycut.stabilization import orientation as O
    _patch_telemetry_zero(monkeypatch)
    spec = _level_spec()
    _patch_level_shifts(monkeypatch, spec.start, refused=True)
    base = build_gyro_path(spec)
    info: dict = {}
    refused_only = build_gyro_path(spec, level_vqf=True)
    for pt, b in zip(refused_only, base):
        assert (pt.t, pt.yaw, pt.pitch, pt.roll) == (
            b.t, b.yaw, b.pitch, b.roll)
    stab = build_gyro_path(spec, level_vqf=True,
                           static_level=True, out_info=info)
    shift = _static_shift_expected(spec)
    assert not stab.pitch_is_levelled
    assert info["level_vqf"]["applied"] is False
    assert info["level_vqf"]["info"]["refused"] == "stubbed refusal"
    assert info["level"]["shift_deg"] == shift
    lam = O.from_rotvec(np.array([[0.0, 0.0, np.radians(shift)]]))[0]
    for pt, b in zip(stab, base):
        assert _geodesic(_slot_quat(pt),
                         O._mul(lam[None, :],
                                _slot_quat(b)[None, :])[0]) < 1e-9


def test_degraded_level_vqf_still_applies_inside_the_builder(
        monkeypatch) -> None:
    """A degraded leveller ships applied; only hard refusals fall back.

    The stub stands for a turn-majority window whose unbridged spans
    ship on the constant hold. The builder composes the levelling
    exactly as for a clean leveller (marked pitch_is_levelled,
    static shift skipped) and carries the degraded flag through in
    its info for the certificate.
    """
    _patch_telemetry_zero(monkeypatch)
    spec = _level_spec()
    _patch_level_shifts(monkeypatch, spec.start, degraded=True)
    info: dict = {}
    stab = build_gyro_path(spec, corner_hz=0.15, level_vqf=True,
                           static_level=True, out_info=info)
    assert stab.pitch_is_levelled
    assert info["level_vqf"]["applied"] is True
    assert info["level_vqf"]["info"]["degraded"] is True
    assert info["level_vqf"]["info"]["roll_tau_settled_s"] == 3.0
    assert info["level_vqf"]["roll_mode"] == "composed(add-tau)"
    assert "level" not in info  # static fallback not run: not refused
    lam = _expected_lambda()
    for pt in stab:
        assert _geodesic(_slot_quat(pt), lam) < 1e-9

@pytest.mark.parametrize("corner,mode,requested_tau_s", [
    # The builder hands in the settled tau its corner predicate
    # selects (0.5 s under the tau-3 corner, else 3.0 s), but the
    # degraded stub -- like the real leveller's guard -- reports
    # the effective tau it used: 3.0 s either way. The certificate
    # mode keeps the tau-3 corner predicate as its tau selector.
    (0.02, "composed(replace-tau)", 0.5),
    (0.05, "composed(replace-tau)", 0.5),
    (0.15, "composed(add-tau)", 3.0),
])
def test_degraded_level_vqf_roll_mode_keeps_the_tau3_corner(
        monkeypatch, corner, mode, requested_tau_s) -> None:
    """A degraded window's effective tau is 3; its mode names that tau.

    The builder's predicate does not read the reported tau: even
    where it handed in the adaptive 0.5 s, a degraded window
    reports (and smooths at) 3.0 s, and the mode is still the
    tau-3 corner predicate -- replace-tau under ~= 0.053 Hz,
    add-tau above it.
    """
    _patch_telemetry_zero(monkeypatch)
    spec = _level_spec()
    seen: dict = {}
    _patch_level_shifts(monkeypatch, spec.start, seen=seen,
                        degraded=True)
    info: dict = {}
    stab = build_gyro_path(spec, corner_hz=corner, level_vqf=True,
                           out_info=info)
    assert info["level_vqf"]["info"]["degraded"] is True
    assert seen["settled_tau_s"] == requested_tau_s
    assert info["level_vqf"]["info"]["roll_tau_settled_s"] == 3.0
    assert info["level_vqf"]["roll_mode"] == mode
    lam = _expected_lambda()
    for pt in stab:
        assert _geodesic(_slot_quat(pt), lam) < 1e-9


def test_vqf_failure_inside_the_builder_is_a_refusal(monkeypatch) -> None:
    """A leveller raising ImportError refuses; no exception escapes.

    The real leveller turns VQF failures into refusals itself; the
    builder guards its boundary the same way, so a failure after
    the sync spend falls back to the static shift with the reason
    recorded instead of aborting the render with a traceback.
    Without static_level the refused slots are the no-level slots
    bit for bit.
    """
    from steadycut.stabilization import orientation as O
    _patch_telemetry_zero(monkeypatch)
    spec = _level_spec()
    _patch_level_shifts(monkeypatch, spec.start,
                        raises=ImportError("no vqf module"))
    base = build_gyro_path(spec)
    info: dict = {}
    refused_only = build_gyro_path(spec, level_vqf=True)
    for pt, b in zip(refused_only, base):
        assert (pt.t, pt.yaw, pt.pitch, pt.roll) == (
            b.t, b.yaw, b.pitch, b.roll)
    stab = build_gyro_path(spec, level_vqf=True,
                           static_level=True, out_info=info)
    shift = _static_shift_expected(spec)
    assert not stab.pitch_is_levelled
    assert info["level_vqf"]["applied"] is False
    assert "ImportError" in info["level_vqf"]["info"]["refused"]
    assert info["level"]["shift_deg"] == shift
    lam = O.from_rotvec(np.array([[0.0, 0.0, np.radians(shift)]]))[0]
    for pt, b in zip(stab, base):
        assert _geodesic(_slot_quat(pt),
                         O._mul(lam[None, :],
                                _slot_quat(b)[None, :])[0]) < 1e-9


def test_world_path_failure_inside_the_builder_falls_back(
        monkeypatch) -> None:
    """A world path raising ImportError falls back; nothing escapes.

    The builder guards its world VQF boundary the same way as the
    levelling one, so a failure there serves the legacy correction
    with the reason recorded instead of aborting after the sync
    spend.
    """
    _patch_telemetry(monkeypatch)

    def fake(*args, **kwargs):
        raise ImportError("no vqf module")

    monkeypatch.setattr(
        "steadycut.core.pipeline.correction_world_axes", fake)
    spec = ClipSpec(source="fake.insv", start=1.0, duration=2.0,
                    framing_pitch=-12.0, profile=X4M)
    base = build_gyro_path(spec)
    info: dict = {}
    stab = build_gyro_path(
        spec, pitch_tau_s=1.0 / (2 * np.pi * 0.02), out_info=info)
    refused = info["world_path"]["refused"]
    assert "vqf world path failed: ImportError" in refused
    for p, b in zip(stab, base):
        assert (p.t, p.yaw, p.pitch, p.roll) == (
            b.t, b.yaw, b.pitch, b.roll)


def test_permuted_map_moves_the_channels(monkeypatch) -> None:
    _patch_telemetry(monkeypatch)
    spec = ClipSpec(source="fake.insv", start=1.0, duration=2.0,
                    framing_pitch=-12.0, profile=X4M)
    pts_x4 = build_gyro_path(spec)
    # Swap the yaw and roll COLUMNS: the strong signal must move from the yaw
    # channel to the roll channel.
    variant = replace(X4M, axis_map=AxisMap(yaw=(0, -1), pitch=(2, -1),
                                            roll=(1, -1)))
    pts_swap = build_gyro_path(replace(spec, profile=variant))
    assert max(abs(p.yaw) for p in pts_swap) < max(abs(p.yaw) for p in pts_x4)
    assert max(abs(p.roll) for p in pts_swap) > max(abs(p.roll) for p in pts_x4)


def test_gyro_pitch_per_frame_follows_the_map(monkeypatch) -> None:
    _patch_telemetry(monkeypatch)
    # X4 pitch column (2) is silent: means ~0. A map naming column 0 sees the
    # 3 deg/s signal: clearly non-zero.
    x4 = gyro_pitch_per_frame("fake.insv", 0.0, 100, fps=100.0,
                              axis_map=X4M.axis_map)
    assert np.nanmax(np.abs(x4)) < 0.05
    variant = replace(X4M, axis_map=AxisMap(yaw=(1, -1), pitch=(0, -1),
                                            roll=(2, -1)))
    other = gyro_pitch_per_frame("fake.insv", 0.0, 100, fps=100.0,
                                 axis_map=variant.axis_map)
    assert np.nanmax(np.abs(other)) > 0.02


def test_a_profile_without_a_measured_map_is_refused(monkeypatch) -> None:
    """Measure-first end to end: no map means no path, never another camera's."""
    import pytest as _pytest
    _patch_telemetry(monkeypatch)
    spec = ClipSpec(source="fake.insv", start=1.0, duration=2.0,
                    framing_pitch=-12.0, profile=X4)   # X4.axis_map is None
    with _pytest.raises(ValueError, match="no measured axis map"):
        build_gyro_path(spec)
