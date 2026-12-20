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


def _level_spec():
    return ClipSpec(source="fake.insv", start=1.0, duration=2.0,
                    framing_pitch=-12.0, profile=X4M)


def _patch_level_shifts(monkeypatch, start, *, refused=False, seen=None,
                        degraded=False, raises=None):
    """Stub the VQF leveller with shifts linear in media time.

    Roll shift = t - start and pitch shift = (t - start) / 2 on the
    wide-context clock the builder passes in, so the resampled value
    at a thinned point is known exactly from the point's own t.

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
        else:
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
        return rel.copy(), 0.5 * rel, info

    monkeypatch.setattr("steadycut.stabilization.vqf_level.level_shifts",
                        fake)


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
    """The builder levels the thinned path itself (backend flag).

    With the stub leveller's shifts known per point, the StabPath
    must carry pitch = levelled pitch and (at the default corner
    0.15 Hz -- the mtb/ground/mtb_travel policy corner, faster
    than the tau-3 corner 1/(2*pi*3) ~= 0.053 Hz, so the window is
    not adaptive and the leveller is handed tau 3) roll = base
    roll + shift, yaw untouched, marked pitch_is_levelled so
    compose_slots adds no framing pitch: the composed pitch is the
    levelled pitch exactly, not levelled + framing. Deleting the
    builder's leveller call fails every assertion here.
    """
    _patch_telemetry(monkeypatch)
    spec = _level_spec()
    _patch_level_shifts(monkeypatch, spec.start)
    base = build_gyro_path(spec)
    info: dict = {}
    stab = build_gyro_path(spec, corner_hz=0.15, level_vqf=True,
                           out_info=info)
    assert stab.pitch_is_levelled
    assert info["level_vqf"]["applied"] is True
    assert info["level_vqf"]["roll_mode"] == "add"
    assert info["level_vqf"]["info"]["shift_p95"] == 2.5
    assert info["level_vqf"]["info"]["roll_tau_settled_s"] == 3.0
    assert len(stab) == len(base)
    for p, b in zip(stab, base):
        assert p.t == b.t and p.yaw == b.yaw
        assert p.roll == pytest.approx(b.roll + p.t, abs=1e-9)
        assert p.pitch == pytest.approx(0.5 * p.t, abs=1e-9)
    slots = compose_slots(stab, spec.framing_pitch)
    for s, p in zip(slots, stab):
        assert s.pitch == p.pitch  # framing pitch discarded, exactly
        assert s.roll == p.roll


@pytest.mark.parametrize("corner,mode,settled_tau_s", [
    # 0.02 Hz (the ski policy corner) and just under the tau-3
    # corner 1/(2*pi*3) ~= 0.053 Hz: the replace-mode windows.
    # The shift replaces and the leveller is handed the adaptive
    # settled tau 0.5 s (it reports that effective tau back).
    (0.02, "replace", 0.5),
    (0.05, "replace", 0.5),
    # 0.15 Hz (the mtb, mtb_travel and ground corners: ground's
    # policy corner is None and the CLI resolves it to this
    # default) is faster than the tau-3 corner: the shift adds and
    # the leveller is handed tau 3 -- exactly the pre-adaptive
    # behaviour. A ski window with --corner 0.15 lands here too:
    # the effective corner, not the policy name, decides.
    (0.15, "add", 3.0),
    # Above the threshold only as an explicit --corner override
    # (no policy corner sits there): add at tau 3.
    (0.30, "add", 3.0),
    (0.40, "add", 3.0),
])
def test_level_vqf_roll_mode_follows_the_builder_corner(
        monkeypatch, corner, mode, settled_tau_s) -> None:
    """Roll slot and handed-in settled tau, keyed on corner_hz.

    The threshold is the tau-3 corner 1/(2*pi*LEVEL_TAU_S): the
    CLI resolves the effective corner (explicit --corner wins
    over the policy corner) and passes it as corner_hz, so this
    predicate is the whole roll-mode and adaptive-tau decision.
    The stub leveller reports the effective tau it was handed, so
    the certificate value is pinned here too.
    """
    _patch_telemetry(monkeypatch)
    spec = _level_spec()
    seen: dict = {}
    _patch_level_shifts(monkeypatch, spec.start, seen=seen)
    base = build_gyro_path(spec, corner_hz=corner)
    info: dict = {}
    stab = build_gyro_path(spec, corner_hz=corner, level_vqf=True,
                           out_info=info)
    assert info["level_vqf"]["roll_mode"] == mode
    assert seen["settled_tau_s"] == settled_tau_s
    assert info["level_vqf"]["info"]["roll_tau_settled_s"] == settled_tau_s
    for p, b in zip(stab, base):
        expected = p.t if mode == "replace" else b.roll + p.t
        assert p.roll == pytest.approx(expected, abs=1e-9)


def test_level_vqf_pitch_is_bare_and_depression_rides_the_aim_pitch(
        monkeypatch) -> None:
    """The builder stores the levelled pitch bare; depression is framing.

    StabPath pitch is the levelled pitch exactly. The framing pitch
    (-12 here) still contributes nothing on a levelled path, and a
    requested depression lands on the Aim pitch in projection:
    composed slot pitch minus levelled pitch is the depression at
    every point. With no depression the composed pitch is the
    levelled pitch unchanged.
    """
    from steadycut.framing.aim import build_aim, compose
    _patch_telemetry(monkeypatch)
    spec = _level_spec()
    _patch_level_shifts(monkeypatch, spec.start)
    stab = build_gyro_path(spec, level_vqf=True)
    for p in stab:
        assert p.pitch == pytest.approx(0.5 * p.t, abs=1e-9)
    slots = compose_slots(stab, spec.framing_pitch)
    assert [s.pitch for s in slots] == [p.pitch for p in stab]
    depressed = compose(
        build_aim(stab, spec.framing_pitch, pitch_depression=-5.0), stab)
    for s, p in zip(depressed, stab):
        assert s.pitch == pytest.approx(p.pitch - 5.0, abs=1e-9)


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
    """static_level adds the measured shift to every roll, pitch bare."""
    _patch_telemetry(monkeypatch)
    spec = _level_spec()
    base = build_gyro_path(spec)
    info: dict = {}
    stab = build_gyro_path(spec, static_level=True, out_info=info)
    shift = _static_shift_expected(spec)
    assert abs(shift) > 1.0  # the synthetic accel really is tilted
    assert not stab.pitch_is_levelled
    assert info["level"]["shift_deg"] == shift
    for p, b in zip(stab, base):
        assert p.roll == pytest.approx(b.roll + shift, abs=1e-12)
        assert p.pitch == b.pitch and p.yaw == b.yaw
    slots = compose_slots(stab, spec.framing_pitch)
    assert [s.pitch for s in slots] == pytest.approx(
        [b.pitch + spec.framing_pitch for b in base])


def test_refused_level_vqf_falls_back_to_the_static_shift(
        monkeypatch) -> None:
    """A refused VQF backend leaves pitch bare and runs the static shift.

    The requested depression drops with the refused pitch (the Aim
    refuses to carry it on an unleveled path; the caller records
    the drop from the same info); the rolls carry the static
    shift instead of the VQF one.

    The stubbed refusal stands for a hard refusal (inverted, no
    anchor, or a VQF failure): a turn-majority window with
    unbridged spans do not refuse; the window ships degraded -- pinned
    by test_degraded_level_vqf_still_applies_inside_the_builder.
    """
    _patch_telemetry(monkeypatch)
    spec = _level_spec()
    _patch_level_shifts(monkeypatch, spec.start, refused=True)
    base = build_gyro_path(spec)
    info: dict = {}
    stab = build_gyro_path(spec, level_vqf=True,
                           static_level=True, out_info=info)
    shift = _static_shift_expected(spec)
    assert not stab.pitch_is_levelled
    assert info["level_vqf"]["applied"] is False
    assert info["level_vqf"]["info"]["refused"] == "stubbed refusal"
    assert info["level"]["shift_deg"] == shift
    for p, b in zip(stab, base):
        assert p.roll == pytest.approx(b.roll + shift, abs=1e-12)
        assert p.pitch == b.pitch


def test_degraded_level_vqf_still_applies_inside_the_builder(
        monkeypatch) -> None:
    """A degraded leveller ships applied; only hard refusals fall back.

    The stub stands for a turn-majority window whose unbridged spans
    ship on the constant hold. The builder applies the shifts
    exactly as for a clean leveller (pitch levelled, roll by the
    corner predicate, static shift skipped) and carries the
    degraded flag through in its info for the certificate.
    """
    _patch_telemetry(monkeypatch)
    spec = _level_spec()
    _patch_level_shifts(monkeypatch, spec.start, degraded=True)
    base = build_gyro_path(spec)
    info: dict = {}
    stab = build_gyro_path(spec, corner_hz=0.15, level_vqf=True,
                           static_level=True, out_info=info)
    assert stab.pitch_is_levelled
    assert info["level_vqf"]["applied"] is True
    assert info["level_vqf"]["info"]["degraded"] is True
    assert info["level_vqf"]["info"]["roll_tau_settled_s"] == 3.0
    assert info["level_vqf"]["roll_mode"] == "add"
    assert "level" not in info  # static fallback not run: not refused
    for p, b in zip(stab, base):
        assert p.roll == pytest.approx(b.roll + p.t, abs=1e-9)
        assert p.pitch == pytest.approx(0.5 * p.t, abs=1e-9)


@pytest.mark.parametrize("corner,mode,requested_tau_s", [
    # The builder hands in the settled tau its corner predicate
    # selects (0.5 s under the tau-3 corner, else 3.0 s), but the
    # degraded stub -- like the real leveller's guard -- reports
    # the effective tau it used: 3.0 s either way. The roll mode
    # keeps the pre-adaptive predicate (threshold 1/(2*pi*3)
    # ~= 0.053 Hz): the ski corner replaces, the mtb/ground
    # corner adds, exactly as before the adaptive tau.
    (0.02, "replace", 0.5),
    (0.05, "replace", 0.5),
    (0.15, "add", 3.0),
])
def test_degraded_level_vqf_roll_mode_keeps_the_tau3_corner(
        monkeypatch, corner, mode, requested_tau_s) -> None:
    """A degraded window's effective tau is 3; its mode is the tau-3 one.

    The builder's predicate does not read the reported tau: even
    where it handed in the adaptive 0.5 s, a degraded window
    reports (and smooths at) 3.0 s, and the mode is still the
    tau-3 corner predicate -- replace under ~= 0.053 Hz, add
    above it.
    """
    _patch_telemetry(monkeypatch)
    spec = _level_spec()
    seen: dict = {}
    _patch_level_shifts(monkeypatch, spec.start, seen=seen,
                        degraded=True)
    base = build_gyro_path(spec, corner_hz=corner)
    info: dict = {}
    stab = build_gyro_path(spec, corner_hz=corner, level_vqf=True,
                           out_info=info)
    assert info["level_vqf"]["info"]["degraded"] is True
    assert seen["settled_tau_s"] == requested_tau_s
    assert info["level_vqf"]["info"]["roll_tau_settled_s"] == 3.0
    assert info["level_vqf"]["roll_mode"] == mode
    for p, b in zip(stab, base):
        expected = p.t if mode == "replace" else b.roll + p.t
        assert p.roll == pytest.approx(expected, abs=1e-9)


def test_vqf_failure_inside_the_builder_is_a_refusal(monkeypatch) -> None:
    """A leveller raising ImportError refuses; no exception escapes.

    The real leveller turns VQF failures into refusals itself; the
    builder guards its boundary the same way, so a failure after
    the sync spend falls back to the static shift with the reason
    recorded instead of aborting the render with a traceback.
    """
    _patch_telemetry(monkeypatch)
    spec = _level_spec()
    _patch_level_shifts(monkeypatch, spec.start,
                        raises=ImportError("no vqf module"))
    base = build_gyro_path(spec)
    info: dict = {}
    stab = build_gyro_path(spec, level_vqf=True,
                           static_level=True, out_info=info)
    shift = _static_shift_expected(spec)
    assert not stab.pitch_is_levelled
    assert info["level_vqf"]["applied"] is False
    assert "ImportError" in info["level_vqf"]["info"]["refused"]
    assert info["level"]["shift_deg"] == shift
    for p, b in zip(stab, base):
        assert p.roll == pytest.approx(b.roll + shift, abs=1e-12)
        assert p.pitch == b.pitch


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
