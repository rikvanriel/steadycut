"""Exact-equality slot goldens on real corpus windows.

Every later leg of the stabilization/framing separation refactors the
slot path (the pts handed to the renderer). Bit-identical behaviour is
the requirement for those legs, and the synthetic tests cannot pin it:
they stub the gyro path with known shifts, so a refactor that changes
real-IMU numerics passes them all. These goldens close that gap: for
four real windows, every framing policy and every flag combination
that rewrites slots, the full t/yaw/pitch/roll series the production
main() hands to render_path is stored as a numeric fixture, and this
test recomputes it through the same main() and asserts exact equality
(float ==, no tolerance).

Two inputs are recorded in the fixture instead of being re-measured
per run, because both are image measurements (ffmpeg renders plus
tracking) whose cost and build sensitivity would swamp the slot
arithmetic they feed, and both already have their own tests:
``framing_pitch`` per policy (passed as --pitch, the manual override
main() itself accepts) and ``sync_offset_ms`` per window (stubbed
measure_sync). Everything downstream of those inputs -- build_gyro_
path per policy corner/yaw/pitch-tau with its levelling backend, pitch
aim, and subject-track coverage where present -- is production code
exercised end to end. The pitch_aim combos pin the merged Aim
semantics (framing.aim): the slot pitch is the stabilisation pitch
correction plus the aim constant, so those combos' pitches differ
from their pre-Aim fixtures by exactly that correction; every other
combo is bit-identical to its pre-Aim fixture.
The render and certificate stages are stubbed exactly as in
test_cli.py's builder-info harness; they consume pts, they do not
produce them.

Corpus absence is a skip, following the real-window pattern in
stabilization/tests/test_world_holder.py: set
STEADYCUT_TEST_CORPUS_DIR to the tree holding the recordings
(default /backup/insta360) and each window whose file is missing
skips its combos. With no corpus at all, every golden test in this
module skips and the fixture-hygiene test still runs.

How the recorded inputs were measured when the fixtures were generated
(mirroring production main()'s derivation, then fed back as inputs):
``framing_pitch`` per policy -- ski: the policy's fixed pitch; mtb:
the dark-mass ladder (ladder.solve over rendered rungs), falling back
to ladder.gravity_fallback when the ladder is unusable, with the same
measured pitch reused for mtb_travel (whose search is mtb's); ground:
the per-recording fitted-cue search, falling back to
ladder.gravity_fallback when no usable cue is fitted or its ladder
is unusable. The gravity fallback pitch is the negated gravity tilt
from the median accelerometer over the window's first 3 s.
``sync_offset_ms`` was measured once per window with the production
measure_sync: a constant-framing render is far-field tracked and its
vertical image motion correlated against gyro pitch over lags, the
peak |r| lag wins, and the offset is -lag_ms (0 when the peak is
below the estimator's threshold). ``framing_pitch_source`` is
provenance for the recorded pitch only -- no test or regeneration
reads it: ``policy-fixed`` is ski's fixed pitch, ``gravity-fallback``
/ ``gravity-fallback-no-cue`` the gravity fallback (the latter when
ground has no fitted cue to build a search from), ``shared-mtb-search``
marks mtb_travel reusing mtb's measured pitch, and a usable ladder
result would be recorded as the ladder itself.

Regeneration: fixtures are refreshed by recomputing every combo
through _capture_slots(), reusing the recorded inputs above verbatim
from the existing fixture (only ``combos`` is rewritten), serialised
as compact sorted JSON with no trailing newline:

    python -m steadycut.tests.test_slot_goldens --regen \
        [--out-dir DIR]          # default: this directory's goldens/

STEADYCUT_REGEN_SLOT_GOLDENS=1 is accepted in place of --regen, and
STEADYCUT_SLOT_GOLDENS_OUT_DIR sets the output directory. Regen
refuses (rather than writing a partial fixture) when a window's
recording is absent from the corpus. It reproduces the committed
fixtures byte for byte; check by regenerating into a scratch
directory and diffing against goldens/.

Vacuous-run guard: exactly EXPECTED_FIXTURE_COUNT fixtures and
EXPECTED_COMBO_COUNT combos are asserted at import time and again in
the hygiene test, so a glob miss or a renamed fixture fails loudly
instead of parametrising zero golden tests and passing.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

GOLDENS_DIR = Path(__file__).parent / "goldens"
CORPUS_DIR = Path(os.environ.get("STEADYCUT_TEST_CORPUS_DIR",
                                   "/backup/insta360"))

# The flag values are part of the combo definition (the combo names in
# the fixtures encode them): depression and aim both pin at -5 degrees.
DEPRESSION_DEG = -5.0
AIM_DEG = -5.0

# Vacuous-run guard counts: 4 policies x 4 combo kinds (base,
# level_vqf, level_vqf_depression, pitch_aim) per window = 16, plus
# ski__level_vqf_subject on the window carrying a subject track = 65.
EXPECTED_FIXTURE_COUNT = 4
EXPECTED_COMBO_COUNT = 65


def _fixtures() -> list[dict]:
    return [json.loads(p.read_text())
            for p in sorted(GOLDENS_DIR.glob("slot_goldens_*.json"))]


FIXTURES = _fixtures()

# Module-level guard (repeated in the hygiene test): a glob miss or a
# renamed fixture must fail collection, not parametrise zero golden
# tests into a vacuous pass.
assert len(FIXTURES) == EXPECTED_FIXTURE_COUNT, (
    f"slot goldens: expected {EXPECTED_FIXTURE_COUNT} fixtures in "
    f"{GOLDENS_DIR}, found {len(FIXTURES)} "
    f"({[fx.get('window') for fx in FIXTURES]})")
assert sum(len(fx["combos"]) for fx in FIXTURES) == EXPECTED_COMBO_COUNT, (
    f"slot goldens: expected {EXPECTED_COMBO_COUNT} combos, found "
    f"{sum(len(fx['combos']) for fx in FIXTURES)}")


def _source_for(fixture: dict) -> Path | None:
    """The recording for a fixture window, or None when absent.

    Camera-original trees (``<name>-Original/<name>.insv``) outrank
    stray same-named copies elsewhere in the corpus (a ``MISC/`` copy
    of one recording carries no trailer and identifies as refused).
    """
    direct = CORPUS_DIR / fixture["insv"]
    if direct.exists():
        return direct
    hits = sorted(CORPUS_DIR.glob(f"*/{fixture['insv']}"),
                  key=lambda p: (not p.parent.name.endswith("-Original"),
                                 str(p)))
    return hits[0] if hits else None


def _flags_for(combo: str, fixture: dict, tmp_path: Path) -> list[str]:
    kind = combo.split("__", 1)[1]
    if kind == "base":
        return []
    if kind == "level_vqf":
        return ["--level-vqf"]
    if kind == "level_vqf_depression":
        return ["--level-vqf", "--pitch-depression", repr(DEPRESSION_DEG)]
    if kind == "pitch_aim":
        return ["--pitch-aim", repr(AIM_DEG)]
    if kind == "level_vqf_subject":
        rows = [{"t": fixture["start"] + s["t_rel"], "yaw": s["yaw"],
                 "pitch": s["pitch"], "conf": s["conf"], "lost": s["lost"]}
                for s in fixture["subject_track"]]
        track = tmp_path / "subject_track.json"
        track.write_text(json.dumps(rows))
        return ["--level-vqf", "--subject-track", str(track)]
    raise AssertionError(f"unknown golden combo kind {kind!r}")


def _capture_slots(monkeypatch, tmp_path, src, fixture, combo):
    """Run production main() to render_path; return the captured pts.

    Render, sync measurement and certificate stages are stubbed (sync
    from the fixture's recorded offset); every slot-producing stage
    is the shipped code. Mirrors the stub set in test_cli.py.
    """
    import steadycut.core.pipeline as pl
    import steadycut.steadycut as S
    from steadycut.core.pipeline import SyncResult
    from steadycut.render import reframe as rf

    policy = combo.split("__", 1)[0]
    captured: dict = {}

    @contextlib.contextmanager
    def fake_claim(out):
        yield tmp_path / "staged.mp4"

    offset = float(fixture["sync_offset_ms"])
    monkeypatch.setattr(pl, "measure_sync", lambda spec, **k: SyncResult(
        lag_ms=-offset, r_best=1.0, r_at_zero=1.0, r_thresh=0.5))
    monkeypatch.setattr(pl, "render_path",
                        lambda spec, pts, staged, **k:
                        captured.update(pts=list(pts)))
    monkeypatch.setattr(pl, "track_far",
                        lambda out: SimpleNamespace(deltas=np.zeros((4, 2))))
    monkeypatch.setattr(pl, "gyro_pitch_per_frame",
                        lambda *a, **k: np.zeros(4))
    monkeypatch.setattr(pl, "correlate", lambda pr, dy: 0.0)
    monkeypatch.setattr(pl, "plate_scale", lambda fov: (1.0, 1.0))
    monkeypatch.setattr(pl, "render_constant", lambda *a, **k: None)
    monkeypatch.setattr(pl, "far_field_score",
                        lambda *a, **k: {"jitter_px": 1.0, "rms_px": 2.0})
    monkeypatch.setattr(pl, "roll_score",
                        lambda *a, **k: {"mean_abs_deg_per_frame": 0.0,
                                         "rms_deg_per_frame": 0.0})
    monkeypatch.setattr("steadycut.metrics.level.level_score",
                        lambda out: {})
    monkeypatch.setattr("steadycut.job.claim_out", fake_claim)
    monkeypatch.setattr(S, "publish", lambda staged, out: None)
    monkeypatch.setattr(rf.render, "stitch_record", {"method": "legacy"},
                        raising=False)

    out = tmp_path / "out.mp4"
    argv = [str(src), "--start", repr(float(fixture["start"])),
            "--dur", repr(float(fixture["duration"])),
            "--out", str(out), "--framing", policy,
            "--pitch", repr(float(fixture["framing_pitch"][policy])),
            "--stitch", "legacy", "--no-2d",
            *_flags_for(combo, fixture, tmp_path)]
    rc = S.main(argv)
    assert rc == 0, f"main() refused {combo} on {src.name}: rc={rc}"
    assert "pts" in captured, f"render_path never called for {combo}"
    pts = captured["pts"]
    return {"t": [float(p.t) for p in pts],
            "yaw": [float(p.yaw) for p in pts],
            "pitch": [float(p.pitch) for p in pts],
            "roll": [float(p.roll) for p in pts]}


def _regen_goldens(out_dir: Path,
                   fixtures: list[dict] | None = None) -> list[Path]:
    """Rewrite fixture combos in out_dir; recorded inputs are reused.

    Only ``combos`` is recomputed (through _capture_slots, exactly as
    the tests do); every other fixture field -- insv, start, duration,
    framing_pitch, framing_pitch_source, sync_offset_ms, subject_track
    -- is carried over verbatim, and the result is serialised as
    compact sorted JSON with no trailing newline, so a regeneration
    over unchanged code reproduces the committed fixtures byte for
    byte. Refuses before writing anything when a window's recording
    is absent from the corpus.
    """
    fixtures = FIXTURES if fixtures is None else fixtures
    sources = {}
    for fixture in fixtures:
        src = _source_for(fixture)
        if src is None:
            raise RuntimeError(
                f"cannot regenerate {fixture['window']}: recording "
                f"{fixture['insv']} not found under "
                f"STEADYCUT_TEST_CORPUS_DIR (default /backup/insta360)")
        sources[fixture["window"]] = src
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for fixture in fixtures:
        combos = {}
        for combo in sorted(fixture["combos"]):
            with tempfile.TemporaryDirectory(
                    prefix="slot-golden-regen-") as tmp:
                with pytest.MonkeyPatch.context() as monkeypatch:
                    combos[combo] = _capture_slots(
                        monkeypatch, Path(tmp),
                        sources[fixture["window"]], fixture, combo)
        regenerated = dict(fixture)
        regenerated["combos"] = combos
        path = out_dir / f"slot_goldens_{fixture['window']}.json"
        path.write_text(json.dumps(regenerated, sort_keys=True,
                                   separators=(",", ":")))
        written.append(path)
    return written


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Regenerate slot golden fixtures (see module docstring).")
    parser.add_argument("--regen", action="store_true",
                        help="recompute all fixture combos (or set "
                             "STEADYCUT_REGEN_SLOT_GOLDENS=1)")
    parser.add_argument("--out-dir", type=Path, default=None,
                        help="output directory (default: goldens/, or "
                             "STEADYCUT_SLOT_GOLDENS_OUT_DIR)")
    args = parser.parse_args(argv)
    if not args.regen and os.environ.get(
            "STEADYCUT_REGEN_SLOT_GOLDENS") != "1":
        parser.error("pass --regen or set STEADYCUT_REGEN_SLOT_GOLDENS=1")
    out_dir = args.out_dir
    if out_dir is None and os.environ.get("STEADYCUT_SLOT_GOLDENS_OUT_DIR"):
        out_dir = Path(os.environ["STEADYCUT_SLOT_GOLDENS_OUT_DIR"])
    if out_dir is None:
        out_dir = GOLDENS_DIR
    try:
        written = _regen_goldens(out_dir)
    except RuntimeError as exc:
        print(f"slot goldens regen refused: {exc}", file=sys.stderr)
        return 2
    for path in written:
        print(path)
    return 0


def _first_mismatch(got: dict, want: dict) -> str:
    for ch in ("t", "yaw", "pitch", "roll"):
        if len(got[ch]) != len(want[ch]):
            return f"{ch}: {len(got[ch])} points, golden has {len(want[ch])}"
        for i, (g, w) in enumerate(zip(got[ch], want[ch])):
            if g != w:
                return f"{ch}[{i}]: recomputed {g!r} != golden {w!r}"
    return "no channel mismatch (lengths differ outside channels?)"


def test_golden_fixtures_carry_no_local_paths() -> None:
    """Fixtures are numeric series plus window identifiers only."""
    assert len(FIXTURES) == EXPECTED_FIXTURE_COUNT, (
        f"expected {EXPECTED_FIXTURE_COUNT} fixtures, "
        f"found {len(FIXTURES)}")
    assert sum(len(fx["combos"]) for fx in FIXTURES) \
        == EXPECTED_COMBO_COUNT, (
            f"expected {EXPECTED_COMBO_COUNT} combos, found "
            f"{sum(len(fx['combos']) for fx in FIXTURES)}")
    for fixture in FIXTURES:
        assert "/" not in fixture["insv"]
        text = (GOLDENS_DIR / f"slot_goldens_{fixture['window']}.json") \
            .read_text()
        assert "/backup/" not in text and "/home/" not in text


@pytest.mark.parametrize(
    "fixture,combo",
    [(fx, combo) for fx in FIXTURES for combo in sorted(fx["combos"])],
    ids=[f"{fx['window']}-{combo}" for fx in FIXTURES
         for combo in sorted(fx["combos"])])
def test_slot_golden_exact_equality(monkeypatch, tmp_path, fixture,
                                    combo) -> None:
    src = _source_for(fixture)
    if src is None:
        pytest.skip(f"needs corpus recording {fixture['insv']} under "
                    f"STEADYCUT_TEST_CORPUS_DIR (default /backup/insta360)")
    got = _capture_slots(monkeypatch, tmp_path, src, fixture, combo)
    want = fixture["combos"][combo]
    assert got == want, _first_mismatch(got, want)


if __name__ == "__main__":
    raise SystemExit(_main())
