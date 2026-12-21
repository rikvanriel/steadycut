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
    assert policy_for("mtb_travel").corner_hz == 0.15
    assert policy_for("ski").corner_hz == 0.02
    # ground registers no corner: the CLI resolves its None to the
    # same 0.15 default above (policy.corner_hz or 0.15 in main).
    assert policy_for("ground").corner_hz is None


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


def test_pitch_depression_requires_level_vqf(capsys) -> None:
    # Every policy levels by default now, so an explicit opt-out is what
    # leaves the depression gate unsatisfied; it still refuses there.
    rc = main(["f.insv", "--start", "0", "--dur", "1", "--framing", "ski",
               "--no-level-vqf", "--pitch-depression", "-5"])
    assert rc == 2
    out = capsys.readouterr().out
    assert "--pitch-depression needs --level-vqf" in out


def test_level_vqf_flag_is_tri_state() -> None:
    """No flag means the framing policy's default, not a silent off."""
    p = build_parser()
    assert p.parse_args([]).level_vqf is None
    assert p.parse_args(["--level-vqf"]).level_vqf is True
    assert p.parse_args(["--no-level-vqf"]).level_vqf is False
    from steadycut.framing.policies import policy_for
    travel, ground, mtb, ski = (policy_for("mtb_travel"),
                                policy_for("ground"), policy_for("mtb"),
                                policy_for("ski"))
    assert travel is not None and travel.level_vqf is True
    assert ground is not None and ground.level_vqf is True
    assert mtb is not None and mtb.level_vqf is True
    assert ski is not None and ski.level_vqf is True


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


def _run_main_with_builder_levelling(monkeypatch, tmp_path: Path, *,
                                     applied: bool,
                                     degraded: bool = False,
                                     pitch_aim: bool = False,
                                     framing: str | None = None,
                                     level_flag: str | None = "--level-vqf"):
    """Run main() to the render call with the builder stubbed.

    The stub returns the StabPath the real builder would have built
    (levelling already applied inside it, or the static fallback when
    the VQF backend refused) and reports the same info through
    out_info; main()'s job is only to pass its levelling flags to the
    builder and record what came back in the certificate. The slot
    arithmetic itself is pinned at backend level in
    core/tests/test_profile_pipeline.py. Returns (rc, builder kwargs,
    captured pts, cert, expected slot pitches).
    """
    import contextlib
    import json
    import math
    from types import SimpleNamespace

    import numpy as np

    import steadycut.steadycut as S
    from steadycut.render import reframe as _rf
    from steadycut.stabilization.path import PathPoint, StabPath

    # Bare levelled pitches as the builder returns them (the -5
    # depression lands on the Aim pitch in projection, not in the
    # builder) and rolls at the four stub points; the refused case
    # carries the bare correction pitch 99 and the base rolls plus
    # the static shift.
    qs = np.array([-20.0, -7.5, 0.0, 12.25])
    base_roll = np.array([0.5, -1.25, 2.0, -3.0])
    if applied:
        pitches = list(qs)
        rolls = [1.0, 2.0, 3.0, 4.0]
    else:
        pitches = [99.0] * 4
        rolls = list(base_roll + 0.5)
    points = [PathPoint(t=10.0 + i, pitch=float(pitches[i]),
                        roll=float(rolls[i]), fov=140.0)
              for i in range(4)]
    profile = SimpleNamespace(
        model="testcam", capabilities={"gyro_stabilize"},
        prestabilized_default=False,
        axis_map=SimpleNamespace(gyro=[1, 0, 0], accel=[0, 1, 0]),
        max_useful_hfov={"4:3": 160.0, "9:16": 120.0})
    captured: dict = {}

    def fake_build(spec, out_info=None, **kwargs):
        captured["build_kwargs"] = kwargs
        if out_info is not None:
            if applied:
                # Mirror the real builder's predicate: adaptive
                # (settled tau 0.5 s, composed(replace-tau)) only under
                # the tau-3 corner; at the default corner here the
                # effective tau is 3.0 s and the mode is add-tau. A
                # degraded window reports tau 3 either way.
                corner = kwargs.get("corner_hz", 0.15)
                adaptive = corner < 1.0 / (2.0 * math.pi * 3.0)
                lv_info = {"shift_p95": 2.5, "turn_frac": 0.25,
                           "roll_tau_settled_s": (
                               0.5 if adaptive and not degraded
                               else 3.0)}
                if degraded:
                    # Turn-majority constant hold, shipped applied.
                    lv_info = {**lv_info, "turn_frac": 0.85,
                               "degraded": True}
                out_info["level_vqf"] = {
                    "applied": True,
                    "info": lv_info,
                    "roll_mode": ("composed(replace-tau)" if adaptive
                                else "composed(add-tau)")}
            else:
                out_info["level_vqf"] = {
                    "applied": False,
                    "info": {"refused": "stubbed refusal",
                             "turn_frac": 0.9}}
                out_info["level"] = {"shift_deg": 0.5, "g_norm": 1.0,
                                     "span_s": 5.0, "n": 123}
        return StabPath(tuple(points), pitch_is_levelled=applied)

    @contextlib.contextmanager
    def fake_claim(out):
        yield tmp_path / "staged.mp4"

    monkeypatch.setattr(
        "steadycut.ingest.cameras.registry.identify",
        lambda *a, **k: {"status": "ok", "via": "test",
                         "model": "testcam", "serial": None,
                         "profile": profile})
    monkeypatch.setattr(
        "steadycut.core.profiles.load_for",
        lambda source: None)
    monkeypatch.setattr(
        "steadycut.core.pipeline.measure_sync",
        lambda spec, **k: SimpleNamespace(lag_ms=0.0, r_best=0.9,
                                          r_thresh=0.1))
    monkeypatch.setattr("steadycut.core.pipeline.build_gyro_path",
                        fake_build)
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
    monkeypatch.setattr("steadycut.core.pipeline.far_field_score",
                        lambda *a, **k: {"jitter_px": 1.0, "rms_px": 2.0})
    monkeypatch.setattr("steadycut.core.pipeline.roll_score",
                        lambda *a, **k: {"mean_abs_deg_per_frame": 0.0,
                                         "rms_deg_per_frame": 0.0})
    monkeypatch.setattr("steadycut.metrics.level.level_score",
                        lambda out: {})

    src = tmp_path / "f.insv"
    src.write_bytes(b"\x00" * 64)
    out = tmp_path / "o.mp4"
    pitch_flags = (["--pitch-aim", "-5"] if pitch_aim
                   else ["--pitch-depression", "-5"])
    argv = [str(src), "--start", "10", "--dur", "5",
            "--out", str(out),
            *(["--level-vqf"] if level_flag == "--level-vqf"
              else ["--no-level-vqf"] if level_flag else []),
            "--pitch", "-10", *pitch_flags,
            "--stitch", "legacy", "--no-2d"]
    if framing is not None:
        argv += ["--framing", framing]
    rc = main(argv)
    cert_path = out.with_suffix(".cert.json")
    cert = json.loads(cert_path.read_text()) if cert_path.exists() else {}
    # Applied: levelled pitches plus the depression the Aim pitch
    # carries (-5). Refused: bare correction 99 + framing -10.
    expected_pitch = (list(qs - 5.0) if applied else [89.0] * 4)
    return rc, captured.get("build_kwargs", {}), \
        captured.get("pts", []), cert, expected_pitch


def test_main_records_the_builder_level_vqf_certificate(
        monkeypatch, tmp_path: Path, capsys) -> None:
    """Applied levelling: cert keys, print, and untouched slots.

    The builder flag wiring is pinned too: main passes its
    --level-vqf/static choices into the builder and the depression
    into the Aim (never the builder). The rendered pitches are the
    levelled pitches plus the Aim depression (the -10 framing pitch
    is discarded by the levelled path), and the rolls pass through
    main unedited.
    """
    rc, kwargs, pts, cert, expected = _run_main_with_builder_levelling(
        monkeypatch, tmp_path, applied=True)
    assert rc == 0
    assert kwargs["level_vqf"] is True
    assert "pitch_depression" not in kwargs
    assert kwargs["static_level"] is True
    assert [p.pitch for p in pts] == pytest.approx(expected)
    assert [p.roll for p in pts] == [1.0, 2.0, 3.0, 4.0]
    assert cert["level_vqf"]["applied"] is True
    assert "degraded" not in cert["level_vqf"]  # present only when true
    assert cert["level_vqf"]["roll_mode"] == "composed(add-tau)"
    assert cert["level_vqf"]["roll_tau_settled_s"] == 3.0
    assert cert["level_vqf"]["static_skipped"] is True
    assert cert["level_vqf"]["shift_p95"] == 2.5
    assert cert["pitch_depression_deg"] == -5.0
    assert "pitch_depression_dropped" not in cert
    assert "roll composed(add-tau)" in capsys.readouterr().out


def test_main_pitch_aim_line_states_trend_relative_semantics(
        monkeypatch, tmp_path: Path, capsys) -> None:
    """Pitch aim composes against the trend; the line says so.

    On the stubbed levelled path the slot pitch is the levelled
    pitch plus the -5 aim (the number a -5 depression would
    produce), the certificate carries pitch_aim_deg, and the CLI
    line reads trend-relative -- never "(absolute)", which was
    the pre-Aim overwrite semantics. The --pitch-aim help states
    the levelled case too.
    """
    rc, _kwargs, pts, cert, expected = _run_main_with_builder_levelling(
        monkeypatch, tmp_path, applied=True, pitch_aim=True)
    assert rc == 0
    assert [p.pitch for p in pts] == pytest.approx(expected)
    assert cert["pitch_aim_deg"] == -5.0
    assert "pitch_depression_deg" not in cert
    out = capsys.readouterr().out
    assert "pitch aim -5.0deg (against the stabilised trend)" in out
    assert "(absolute)" not in out
    helps = {a.option_strings[0]: a.help
             for a in build_parser()._actions
             if a.option_strings}
    assert "levelled pitch + DEG" in helps["--pitch-aim"]
    assert "stabilised trend" in helps["--pitch-aim"]


def test_main_records_a_degraded_level_vqf_certificate(
        monkeypatch, tmp_path: Path, capsys) -> None:
    """Degraded levelling ships applied with cert degraded=true.

    The stub stands for a turn-majority window whose unbridged
    spans ship on the constant hold: main records applied plus
    degraded (a JSON true, not a rounded number), keeps the
    depression, and prints the degraded line. Slots are the
    applied ones, untouched by main.
    """
    rc, _kwargs, pts, cert, expected = _run_main_with_builder_levelling(
        monkeypatch, tmp_path, applied=True, degraded=True)
    assert rc == 0
    assert cert["level_vqf"]["applied"] is True
    assert cert["level_vqf"]["degraded"] is True
    assert cert["level_vqf"]["roll_tau_settled_s"] == 3.0
    assert cert["level_vqf"]["static_skipped"] is True
    assert cert["pitch_depression_deg"] == -5.0
    assert "pitch_depression_dropped" not in cert
    assert [p.pitch for p in pts] == pytest.approx(expected)
    assert "vqf level degraded" in capsys.readouterr().out


def test_main_reports_a_dropped_depression_when_the_builder_refuses(
        monkeypatch, tmp_path: Path, capsys) -> None:
    """Refused levelling: cert and line say the depression was dropped.

    Both halves are pinned: the CLI line a user sees, and the
    certificate key a later reader sees -- with no applied-depression
    key beside them. The rendered pitch is the bare correction plus
    the composed framing pitch (99 + -10) and the rolls are the
    builder's static-fallback rolls, neither edited by main.

    The stubbed refusal stands for a hard refusal (inverted, no
    anchor, or a VQF failure): a turn-majority window with
    unbridged spans do not refuse; the window ships degraded -- pinned
    by the degraded certificate test above.
    """
    rc, kwargs, pts, cert, expected = _run_main_with_builder_levelling(
        monkeypatch, tmp_path, applied=False)
    assert rc == 0
    assert kwargs["level_vqf"] is True
    out = capsys.readouterr().out
    assert "vqf level REFUSED (stubbed refusal)" in out
    assert "pitch depression ignored (vqf refused)" in out
    assert cert["level_vqf"]["applied"] is False
    assert cert["level_vqf"]["reason"] == "stubbed refusal"
    assert cert["pitch_depression_dropped"] is True
    assert "pitch_depression_deg" not in cert
    assert [p.pitch for p in pts] == expected
    assert [p.roll for p in pts] == [1.0, -0.75, 2.5, -2.5]


def test_main_mtb_travel_levels_by_default(
        monkeypatch, tmp_path: Path, capsys) -> None:
    """No level flag under mtb_travel: the builder is asked to level.

    The policy default also satisfies --pitch-depression (the harness
    passes it), the applied certificate is recorded, and the default
    line prints. The builder is stubbed, as in the tests above.
    """
    rc, kwargs, _pts, cert, _expected = _run_main_with_builder_levelling(
        monkeypatch, tmp_path, applied=True, framing="mtb_travel",
        level_flag=None)
    assert rc == 0
    assert kwargs["level_vqf"] is True
    assert cert["level_vqf"]["applied"] is True
    assert cert["pitch_depression_deg"] == -5.0
    assert "vqf level on by default (policy mtb_travel)" \
        in capsys.readouterr().out


def test_main_mtb_travel_no_level_vqf_selects_the_static_shift(
        monkeypatch, tmp_path: Path) -> None:
    """Explicit --no-level-vqf beats the policy default."""
    rc, kwargs, _pts, cert, _expected = _run_main_with_builder_levelling(
        monkeypatch, tmp_path, applied=False, framing="mtb_travel",
        level_flag="--no-level-vqf", pitch_aim=True)
    assert rc == 0
    assert kwargs["level_vqf"] is False
    assert "level_vqf" not in cert


def test_main_ground_levels_by_default(
        monkeypatch, tmp_path: Path, capsys) -> None:
    """No level flag under ground: the builder is asked to level.

    The policy default also satisfies --pitch-depression (the harness
    passes it), the applied certificate is recorded, and the default
    line prints. The builder is stubbed, as in the tests above. The
    manual --pitch in the harness keeps the fitted-cue search out of
    this pin: levelling is what is under test, not cue resolution.
    """
    rc, kwargs, _pts, cert, _expected = _run_main_with_builder_levelling(
        monkeypatch, tmp_path, applied=True, framing="ground",
        level_flag=None)
    assert rc == 0
    assert kwargs["level_vqf"] is True
    assert cert["level_vqf"]["applied"] is True
    assert cert["pitch_depression_deg"] == -5.0
    assert "vqf level on by default (policy ground)" \
        in capsys.readouterr().out


def test_main_ground_no_level_vqf_selects_the_static_shift(
        monkeypatch, tmp_path: Path) -> None:
    """Explicit --no-level-vqf beats the ground policy default."""
    rc, kwargs, _pts, cert, _expected = _run_main_with_builder_levelling(
        monkeypatch, tmp_path, applied=False, framing="ground",
        level_flag="--no-level-vqf", pitch_aim=True)
    assert rc == 0
    assert kwargs["level_vqf"] is False
    assert "level_vqf" not in cert


def test_main_mtb_levels_by_default(
        monkeypatch, tmp_path: Path, capsys) -> None:
    """No level flag under mtb: the builder is asked to level.

    The policy default also satisfies --pitch-depression (the harness
    passes it), the applied certificate is recorded, and the default
    line prints. The builder is stubbed, as in the tests above.
    """
    rc, kwargs, _pts, cert, _expected = _run_main_with_builder_levelling(
        monkeypatch, tmp_path, applied=True, framing="mtb",
        level_flag=None)
    assert rc == 0
    assert kwargs["level_vqf"] is True
    assert cert["level_vqf"]["applied"] is True
    assert cert["pitch_depression_deg"] == -5.0
    assert "vqf level on by default (policy mtb)" \
        in capsys.readouterr().out


def test_main_mtb_no_level_vqf_selects_the_static_shift(
        monkeypatch, tmp_path: Path) -> None:
    """Explicit --no-level-vqf beats the mtb policy default."""
    rc, kwargs, _pts, cert, _expected = _run_main_with_builder_levelling(
        monkeypatch, tmp_path, applied=False, framing="mtb",
        level_flag="--no-level-vqf", pitch_aim=True)
    assert rc == 0
    assert kwargs["level_vqf"] is False
    assert "level_vqf" not in cert


def test_main_ski_levels_by_default(
        monkeypatch, tmp_path: Path, capsys) -> None:
    """No level flag under ski: the builder is asked to level.

    The policy default also satisfies --pitch-depression (the harness
    passes it), the applied certificate is recorded, and the default
    line prints. The builder is stubbed, as in the tests above.
    """
    rc, kwargs, _pts, cert, _expected = _run_main_with_builder_levelling(
        monkeypatch, tmp_path, applied=True, framing="ski",
        level_flag=None)
    assert rc == 0
    assert kwargs["level_vqf"] is True
    assert cert["level_vqf"]["applied"] is True
    assert cert["pitch_depression_deg"] == -5.0
    assert "vqf level on by default (policy ski)" \
        in capsys.readouterr().out


def test_main_ski_no_level_vqf_selects_the_static_shift(
        monkeypatch, tmp_path: Path) -> None:
    """Explicit --no-level-vqf beats the ski policy default."""
    rc, kwargs, _pts, cert, _expected = _run_main_with_builder_levelling(
        monkeypatch, tmp_path, applied=False, framing="ski",
        level_flag="--no-level-vqf", pitch_aim=True)
    assert rc == 0
    assert kwargs["level_vqf"] is False
    assert "level_vqf" not in cert
