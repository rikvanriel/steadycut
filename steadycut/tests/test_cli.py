"""CLI tests: parsing and refusal paths. No footage needed."""
from pathlib import Path

import pytest

from steadycut.steadycut import build_parser, main, refuse


def test_parser_leaves_window_to_main_or_job(monkeypatch) -> None:
    # source/start/dur are optional at parse level so a bare
    # `steadycut --job gui_job.json` parses; main() refuses when neither
    # argv nor the envelope supplies the full window.
    a = build_parser().parse_args([])
    assert (a.source, a.start, a.dur) == (None, None, None)
    assert main(["f.insv", "--check"]) == 2  # --check needs a window


def test_parser_stitch_default_is_blend() -> None:
    # The delivered default is the working seam; legacy is explicit-only.
    assert build_parser().parse_args([]).stitch == "blend"
    assert build_parser().parse_args(
        ["f.insv", "--stitch", "legacy"]).stitch == "legacy"


def test_bare_invocation_opens_the_gui(monkeypatch) -> None:
    import steadycut.steadycut as S
    launched = []
    monkeypatch.setattr(S, "launch_gui",
                        lambda: launched.append(True) or 0)
    assert main([]) == 0
    assert launched == [True]


def test_source_without_window_opens_gui_on_that_media(monkeypatch) -> None:
    import steadycut.steadycut as S
    seen = []
    monkeypatch.setattr(S, "launch_gui",
                        lambda *a: seen.append(a) or 0)
    assert main(["f.insv"]) == 0
    assert seen == [("f.insv", None)]
    assert main(["f.insv", "--out", "o.mp4"]) == 0
    assert seen[-1] == ("f.insv", "o.mp4")


def test_half_window_refuses_instead_of_opening_gui(monkeypatch,
                                                    capsys) -> None:
    # Only a sourceless window opens the picker: --start without --dur
    # (or vice versa) is a half window, refused with the usage.
    import steadycut.steadycut as S
    seen = []
    monkeypatch.setattr(S, "launch_gui",
                        lambda *a: seen.append(a) or 0)
    assert main(["f.insv", "--start", "10"]) == 2
    assert main(["f.insv", "--dur", "5"]) == 2
    assert seen == []  # never launched
    assert "both --start and --dur" in capsys.readouterr().out


def test_gui_main_refuses_headless_without_aborting(monkeypatch) -> None:
    # With [gui] installed and no display, QApplication aborts (rc 134
    # core dump). The entry point refuses cleanly instead.
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    monkeypatch.setenv("QT_QPA_PLATFORM", "xcb")
    from steadycut.gui import app as A
    assert A.main([]) == 2


def test_gui_without_extra_is_a_clean_refusal(monkeypatch, capsys) -> None:
    import steadycut.steadycut as S
    import builtins
    real_import = builtins.__import__

    def no_gui(name, *args, **kwargs):
        if name == "steadycut.gui.app":
            raise ImportError("No module named PySide6")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_gui)
    assert S.launch_gui() == 2
    assert "steadycut[gui]" in capsys.readouterr().out
    b = build_parser().parse_args(["f.insv", "--start", "10", "--dur", "5"])
    assert (b.source, b.start, b.dur) == ("f.insv", 10.0, 5.0)
    assert b.tall is False and b.no_2d is False
    c = build_parser().parse_args(
        ["f.insv", "--start", "10", "--dur", "5", "--tall", "--pitch", "-14"])
    assert c.tall is True and c.pitch == -14.0


def test_refuse_returns_2_and_names_next_step(capsys) -> None:
    assert refuse("no dark mass", "re-try with --pitch") == 2
    out = capsys.readouterr().out
    assert "no dark mass" in out and "--pitch" in out


def test_non_camera_file_refuses(tmp_path: Path) -> None:
    fake = tmp_path / "plain.mp4"
    fake.write_bytes(b"\x00" * 512)
    rc = main([str(fake), "--start", "0", "--dur", "1",
               "--out", str(tmp_path / "o.mp4")])
    assert rc == 2
    assert not (tmp_path / "o.mp4").exists()  # no clip claimed


def test_the_corner_default_is_the_validated_one() -> None:
    """The tuning default is a measurement, so pin it in both of its homes.

    It was adopted because 0.15 Hz beat 0.5 Hz on every window of a
    multi-clip far-field validation; a change here should be a deliberate
    re-measurement, not a drift back to a rounder number. The CLI default
    is None (policy-owned: mtb resolves to 0.15, ski to 0.02); the library
    default stays 0.15, and an explicit --corner always wins.
    """
    import inspect
    from steadycut.core import pipeline as P
    a = build_parser().parse_args(["f.insv", "--start", "1", "--dur", "2"])
    lib = inspect.signature(P.build_gyro_path).parameters["corner_hz"].default
    assert a.corner is None  # policy-owned; see policy.corner_hz
    assert lib == 0.15
    from steadycut.framing.policies import policy_for
    assert policy_for("mtb").corner_hz == 0.15


def _exdev_once(monkeypatch):
    """Make the first os.replace of the test fail as if crossing a device.

    The CLI stages its work in the system temp dir while the footage and the
    output normally live on a data disk, so this is the real case, not a
    contrived one: an EXDEV failure ("Invalid cross-device link") on the
    first move and a working one after.
    """
    import os
    real = os.replace
    state = {"n": 0}

    def fake(src, dst):
        state["n"] += 1
        if state["n"] == 1:
            raise OSError(18, "Invalid cross-device link")
        return real(src, dst)

    monkeypatch.setattr(os, "replace", fake)
    return state


def test_publish_survives_a_cross_device_move(tmp_path, monkeypatch) -> None:
    from steadycut.steadycut import publish

    staged = tmp_path / "stage" / "hybrid.mp4"
    staged.parent.mkdir()
    staged.write_bytes(b"stabilised bytes")
    out = tmp_path / "deliver" / "clip.mp4"
    out.parent.mkdir()

    _exdev_once(monkeypatch)
    publish(staged, out)
    assert out.read_bytes() == b"stabilised bytes"      # delivered anyway
    assert not staged.exists()                          # staged copy cleaned up
    assert not out.with_name(out.name + ".part").exists()   # no litter


def test_a_bare_replace_does_not_survive_it(tmp_path, monkeypatch) -> None:
    """Control: the call publish replaces has no fallback and does raise.

    Without this the test above only asserts "the bytes arrived", which a
    degenerate implementation satisfies by never moving at all.
    """
    import pytest

    staged = tmp_path / "stage" / "hybrid.mp4"
    staged.parent.mkdir()
    staged.write_bytes(b"stabilised bytes")
    out = tmp_path / "deliver" / "clip.mp4"
    out.parent.mkdir()

    _exdev_once(monkeypatch)
    with pytest.raises(OSError):
        staged.replace(out)
    assert not out.exists()


def test_no_function_local_numpy_shadow():
    """main() crashed post-bake whenever --repair was off: two try-block
    'import numpy as np' made np function-local, so the module import
    never served. No function may re-import a module-level name."""
    import ast
    from pathlib import Path
    tree = ast.parse(Path("steadycut/steadycut.py").read_text())
    mod_imports = set()
    for n in tree.body:
        if isinstance(n, ast.Import):
            mod_imports.update(a.asname or a.name.split(".")[0]
                               for a in n.names)
    bad = []
    for n in ast.walk(tree):
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for x in ast.walk(n):
                if isinstance(x, ast.Import):
                    for a in x.names:
                        if (a.asname or a.name.split(".")[0]) in mod_imports:
                            bad.append(f"{n.name}:{x.lineno}")
    assert not bad, bad


def test_pitch_depression_offset_is_constant_over_swinging_pitch() -> None:
    """Slot pitch minus levelled pitch is the depression, at every swing.

    The levelled pitch (`q`) carries the camera's +-20 deg swing; the
    depression must ride on it as a constant, never replace it with an
    absolute aim. Other slots pass through untouched.
    """
    import math

    from steadycut.stabilization.path import PathPoint
    from steadycut.steadycut import apply_pitch_depression

    qs = [20.0 * math.sin(i * 0.7) for i in range(25)]
    assert max(qs) > 19.0 and min(qs) < -19.0  # the swing really swings
    pts = [PathPoint(t=i * 0.25, yaw=3.0 * i, pitch=99.0,
                     roll=-2.0 * i, fov=140.0) for i in range(len(qs))]
    for deg in (0.0, -5.0, -10.0):
        out = apply_pitch_depression(pts, qs, deg)
        assert [p.pitch - q for p, q in zip(out, qs)] == \
            pytest.approx([deg] * len(qs))
        assert [(p.t, p.yaw, p.roll, p.fov) for p in out] == \
               [(p.t, p.yaw, p.roll, p.fov) for p in pts]


def test_pitch_depression_default_is_the_levelled_pitch_unchanged() -> None:
    """No flag (None) and an explicit zero both pin pitch == q exactly."""
    from steadycut.stabilization.path import PathPoint
    from steadycut.steadycut import apply_pitch_depression

    assert build_parser().parse_args(
        ["f.insv", "--start", "1", "--dur", "2"]).pitch_depression is None
    qs = [-20.0, -7.5, 0.0, 12.25, 20.0]
    pts = [PathPoint(t=float(i)) for i in range(len(qs))]
    for deg in (None, 0.0):
        out = apply_pitch_depression(pts, qs, deg)
        assert [p.pitch for p in out] == qs


def test_pitch_depression_requires_level_vqf(capsys) -> None:
    rc = main(["f.insv", "--start", "0", "--dur", "1",
               "--pitch-depression", "-5"])
    assert rc == 2
    out = capsys.readouterr().out
    assert "--pitch-depression needs --level-vqf" in out


def test_pitch_depression_is_mutually_exclusive_with_pitch_aim(capsys) -> None:
    rc = main(["f.insv", "--start", "0", "--dur", "1", "--level-vqf",
               "--pitch-aim", "-5", "--pitch-depression", "-10"])
    assert rc == 2
    out = capsys.readouterr().out
    assert "mutually exclusive" in out
    assert "--pitch-aim" in out and "--pitch-depression" in out


def test_pitch_depression_round_trips_through_the_job_envelope(
        tmp_path: Path) -> None:
    """Literal argv and a --job envelope carry the same depression value."""
    from steadycut.job import ENVELOPE_KEYS, apply_envelope, load_envelope, \
        write_envelope

    assert "pitch_depression" in ENVELOPE_KEYS
    src = tmp_path / "f.insv"
    src.write_bytes(b"\x00" * 64)
    literal = build_parser().parse_args(
        [str(src), "--start", "10", "--dur", "5", "--level-vqf",
         "--pitch-depression", "-5"])
    write_envelope(tmp_path / "j.json", dict(vars(literal)))
    argv = [str(src), "--start", "10", "--dur", "5",
            "--job", str(tmp_path / "j.json")]
    ns = build_parser().parse_args(argv)
    apply_envelope(ns, load_envelope(tmp_path / "j.json"), argv)
    assert ns.pitch_depression == literal.pitch_depression == -5.0
    assert ns.level_vqf == literal.level_vqf is True


def _run_main_through_level_vqf(monkeypatch, tmp_path: Path, *,
                                refused: bool, framing: str = "mtb",
                                extra_argv=(), depression=-5.0):
    """Run main() to the render call with the hardware stages stubbed.

    The gyro path, telemetry and leveller are fakes with known shifts;
    the path handed to the renderer is captured and the certificate
    main() writes is read back. `depression` of None omits
    --pitch-depression. Returns (rc, captured pts, cert,
    (pitch shifts, roll shifts, base rolls)).
    """
    import contextlib
    import json
    from types import SimpleNamespace

    import numpy as np

    import steadycut.steadycut as S
    from steadycut.render import reframe as _rf
    from steadycut.stabilization.path import PathPoint

    pitch_q = np.array([-20.0, -7.5, 0.0, 12.25])
    roll_d = np.array([1.0, 2.0, 3.0, 4.0])
    # Nonzero, mixed-sign base rolls: replace (roll == dl) differs
    # from add (roll == base + dl) at every point.
    base_roll = np.array([0.5, -1.25, 2.0, -3.0])
    base_pts = [PathPoint(t=10.0 + i, pitch=99.0, roll=float(r),
                          fov=140.0)
                for i, r in enumerate(base_roll)]
    imu = SimpleNamespace(time_s=np.linspace(0.0, 30.0, 301),
                          gyro=np.zeros((301, 3)),
                          accel=np.zeros((301, 3)))
    profile = SimpleNamespace(
        model="testcam", capabilities={"gyro_stabilize"},
        prestabilized_default=False,
        axis_map=SimpleNamespace(gyro=[1, 0, 0], accel=[0, 1, 0]),
        max_useful_hfov={"4:3": 160.0, "9:16": 120.0})
    captured: dict = {}

    def fake_level_shifts(*args, **kwargs):
        if refused:
            return roll_d, pitch_q, {"refused": "stubbed refusal"}
        return roll_d, pitch_q, {"shift_p95": 2.5, "turn_frac": 0.25}

    def fake_resample(path_t, imu_t, shifts, start):
        return pitch_q if shifts is pitch_q else roll_d

    @contextlib.contextmanager
    def fake_claim(out):
        yield tmp_path / "staged.mp4"

    monkeypatch.setattr(
        "steadycut.ingest.cameras.registry.identify",
        lambda *a, **k: {"status": "ok", "via": "test",
                         "model": "testcam", "serial": None,
                         "profile": profile})
    monkeypatch.setattr("steadycut.core.profiles.load_for",
                        lambda source: None)
    monkeypatch.setattr(
        "steadycut.core.pipeline.measure_sync",
        lambda spec, **k: SimpleNamespace(lag_ms=0.0, r_best=0.9,
                                          r_thresh=0.1))
    monkeypatch.setattr("steadycut.core.pipeline.build_gyro_path",
                        lambda spec, **k: list(base_pts))
    monkeypatch.setattr("steadycut.ingest.telemetry.read_telemetry",
                        lambda source, profile=None: imu)
    monkeypatch.setattr("steadycut.stabilization.vqf_level.level_shifts",
                        fake_level_shifts)
    monkeypatch.setattr(
        "steadycut.stabilization.vqf_level.resample_shifts",
        fake_resample)
    monkeypatch.setattr(
        "steadycut.stabilization.level.measure_shift",
        lambda *a, **k: {"shift_deg": 0.5, "g_norm": 1.0, "span_s": 5.0})
    monkeypatch.setattr(
        "steadycut.core.pipeline.render_path",
        lambda spec, pts, staged, **k: captured.update(pts=list(pts)))
    monkeypatch.setattr("steadycut.job.claim_out", fake_claim)
    monkeypatch.setattr(S, "publish", lambda staged, out: None)
    monkeypatch.setattr(_rf.render, "stitch_record",
                        {"method": "legacy"}, raising=False)
    monkeypatch.setattr(
        "steadycut.core.pipeline.track_far",
        lambda out: SimpleNamespace(deltas=np.zeros((4, 2))))
    monkeypatch.setattr("steadycut.core.pipeline.gyro_pitch_per_frame",
                        lambda *a, **k: np.zeros(4))
    monkeypatch.setattr("steadycut.core.pipeline.correlate",
                        lambda pr, dy: 0.0)
    monkeypatch.setattr("steadycut.core.pipeline.plate_scale",
                        lambda fov: (1.0, 1.0))
    monkeypatch.setattr("steadycut.core.pipeline.render_constant",
                        lambda *a, **k: None)
    monkeypatch.setattr(
        "steadycut.core.pipeline.far_field_score",
        lambda *a, **k: {"jitter_px": 1.0, "rms_px": 2.0})
    monkeypatch.setattr(
        "steadycut.core.pipeline.roll_score",
        lambda *a, **k: {"mean_abs_deg_per_frame": 0.0,
                         "rms_deg_per_frame": 0.0})
    monkeypatch.setattr("steadycut.metrics.level.level_score",
                        lambda out: {})

    src = tmp_path / "f.insv"
    src.write_bytes(b"\x00" * 64)
    out = tmp_path / "o.mp4"
    argv = [str(src), "--start", "10", "--dur", "5",
            "--out", str(out), "--level-vqf",
            "--framing", framing, "--pitch", "-10",
            "--stitch", "legacy", "--no-2d", *extra_argv]
    if depression is not None:
        argv += ["--pitch-depression", str(depression)]
    rc = main(argv)
    cert_path = out.with_suffix(".cert.json")
    cert = json.loads(cert_path.read_text()) if cert_path.exists() else {}
    return rc, captured.get("pts", []), cert, (pitch_q, roll_d, base_roll)


def test_level_vqf_branch_applies_pitch_depression(monkeypatch,
                                                   tmp_path: Path) -> None:
    """End to end: the rendered path carries q + DEG, not just q.

    The unit tests pin the offset function itself; this pins the
    wiring -- that the level-vqf branch of main() applies it to the
    path it renders. Without that application the pitches below are
    exactly q and this fails.
    """
    rc, pts, cert, (qs, dl, base_roll) = _run_main_through_level_vqf(
        monkeypatch, tmp_path, refused=False)
    assert rc == 0
    assert [p.pitch for p in pts] == pytest.approx(list(qs - 5.0))
    assert [p.roll for p in pts] == pytest.approx(list(base_roll + dl))
    assert cert["pitch_depression_deg"] == -5.0
    assert cert["level_vqf"]["applied"] is True
    assert "pitch_depression_dropped" not in cert


@pytest.mark.parametrize("framing, extra_argv, depression, mode", [
    # mtb's default 0.15 Hz corner is faster than the level-smoothing
    # corner, so the shift adds to the base roll.
    ("mtb", (), -5.0, "add"),
    # ski's 0.02 Hz corner is slower: the shift replaces the base roll.
    ("ski", (), -5.0, "replace"),
    # No pitch depression: still replace (roll mode is not tied to it).
    ("ski", (), None, "replace"),
    # An explicit --corner wins over the policy corner: ski at
    # 0.15 Hz adds again.
    ("ski", ("--corner", "0.15"), -5.0, "add"),
])
def test_level_vqf_roll_mode_follows_effective_corner(
        monkeypatch, tmp_path: Path, capsys, framing, extra_argv,
        depression, mode) -> None:
    """Roll slot is dl alone or base + dl, keyed on the effective corner.

    The threshold is the level-smoothing corner
    1 / (2 * pi * LEVEL_TAU_S): below it the level shift replaces
    the base roll, above it the shift adds. The explicit-corner
    case pins that the effective corner (after --corner) decides,
    not the framing policy's own corner.
    """
    rc, pts, cert, (qs, dl, base_roll) = _run_main_through_level_vqf(
        monkeypatch, tmp_path, refused=False, framing=framing,
        extra_argv=extra_argv, depression=depression)
    assert rc == 0
    expected_roll = dl if mode == "replace" else base_roll + dl
    assert [p.roll for p in pts] == pytest.approx(list(expected_roll))
    offset = 0.0 if depression is None else depression
    assert [p.pitch for p in pts] == pytest.approx(list(qs + offset))
    assert cert["level_vqf"]["roll_mode"] == mode
    assert f"roll {mode}" in capsys.readouterr().out


def test_pitch_depression_dropped_is_reported_when_level_vqf_refuses(
        monkeypatch, tmp_path: Path, capsys) -> None:
    """A refused leveller says the requested depression was dropped.

    Both halves are pinned: the CLI line a user sees, and the
    certificate key a later reader sees -- with no applied-depression
    key beside them, and the path's pitch untouched by the refused
    branch (the stub correction 99 plus the harness framing pitch -10,
    composed before the branch runs).
    """
    rc, pts, cert, _ = _run_main_through_level_vqf(
        monkeypatch, tmp_path, refused=True)
    assert rc == 0
    assert "pitch depression ignored (vqf refused)" in \
        capsys.readouterr().out
    assert cert["pitch_depression_dropped"] is True
    assert "pitch_depression_deg" not in cert
    assert cert["level_vqf"]["applied"] is False
    assert [p.pitch for p in pts] == [89.0] * 4


def test_applied_level_vqf_discards_the_nonzero_framing_pitch(
        monkeypatch, tmp_path: Path) -> None:
    """Applied level-vqf writes pitch=q, discarding the framing pitch.

    The harness passes --pitch -10, so the slots composed before the
    level-vqf branch carry framing pitch -10. The branch replaces the
    pitch slot with the levelled pitch q: the rendered pitches are
    exactly q, not q-10. Composing the framing pitch after the branch
    (instead of before it) would put q-10 here and fail. This
    preserves the behaviour from before the StabPath split, where the
    builder's framing pitch was likewise discarded by pitch=q; whether
    framing pitch and depression should merge instead is a later,
    deliberate change, not this one.
    """
    rc, pts, cert, (qs, _dl, _base_roll) = _run_main_through_level_vqf(
        monkeypatch, tmp_path, refused=False, depression=None)
    assert rc == 0
    assert cert["level_vqf"]["applied"] is True
    assert [p.pitch for p in pts] == pytest.approx(list(qs))
