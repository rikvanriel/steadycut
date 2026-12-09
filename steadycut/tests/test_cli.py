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
