"""Pins for the plateau-null fitted FOV pair (185.6/197.5).

The pair is a per-body fitted registration parameter for serial
IBMYA2410M3EB5 (far-field crest/B4 plateau minimax), not a physical
FOV. It is also the bench default pair. For the fitted serial it must
win over a stored registry profile; for every other serial the stored
profile keeps winning exactly as before.

Hermetic: fixture registry in a tmp XDG dir, footage extraction and
the fresh grid fit monkeypatched out, no camera media.
"""
import numpy as np
import pytest

from steadycut.ingest.cameras import registry as R
import steadycut.render.optics_select as S
import steadycut.render.stitch as stitch_mod
from steadycut.render.stitch import StitchSpec

SERIAL = "IBMYA2410M3EB5"


@pytest.fixture
def cfg(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    return tmp_path


@pytest.fixture
def fake_frames(monkeypatch):
    arr = np.full((64, 64, 3), 128, np.uint8)
    monkeypatch.setattr(S, "_frames", lambda source, times=None: [(arr, arr)])
    return arr


def _prof(fa, fb, **kw):
    d = {"fov_a": fa, "fov_b": fb, "fw": "v1"}
    d.update(kw)
    return d


def test_spec_defaults_are_the_plateau_pair():
    s = StitchSpec()
    assert (s.lens_fov_a, s.lens_fov_b) == (185.6, 197.5)
    assert (stitch_mod.LENS_FOV_A, stitch_mod.LENS_FOV_B) == (185.6, 197.5)


def test_fitted_pair_constants_name_the_bench_body():
    assert stitch_mod.FITTED_FOV_A == 185.6
    assert stitch_mod.FITTED_FOV_B == 197.5
    assert stitch_mod.FITTED_FOV_SERIAL == SERIAL
    assert stitch_mod.FITTED_FOV_SERIAL == stitch_mod.ROLL_B_SERIAL


def test_fitted_literals_match_defaults_today():
    # Drift pin: FITTED_* are independent literals (the defaults may
    # move without moving the per-body fit), but they are deliberately
    # equal today. A failure here means one side moved -- update the
    # other side, and this pin, together and on purpose.
    assert stitch_mod.FITTED_FOV_A == stitch_mod.LENS_FOV_A
    assert stitch_mod.FITTED_FOV_B == stitch_mod.LENS_FOV_B


def test_fitted_pair_is_full_globe():
    # 185.6 + 197.5 > 360 today; pin it so a future literal edit that
    # opens coverage holes fails loudly instead of serving a hole.
    from steadycut.render.sphere_maps import full_globe_ok
    ok, joint = full_globe_ok(stitch_mod.FITTED_FOV_A,
                              stitch_mod.FITTED_FOV_B)
    assert ok
    assert joint > 0


def test_fitted_serial_serves_candidate_over_stored_profile(cfg, monkeypatch):
    R.record_measured(SERIAL, model="Insta360 X4", fw="v1")
    entry = R.record_optics(SERIAL, _prof(184.0, 186.5), serial_known=True)
    stored_id = entry["optics"][-1]["id"]

    def _boom(source, times=None):
        raise AssertionError("fitted pair must serve without frames/fresh fit")

    monkeypatch.setattr(S, "_frames", _boom)
    prof, fresh = S.select_optics("clip.insv", SERIAL, "v1", True)
    assert (prof["fov_a"], prof["fov_b"]) == (185.6, 197.5)
    assert prof["fov_source"] == "fitted-pair"
    assert prof["id"] is None
    assert prof["superseded_optics"] == [stored_id]
    assert fresh is False
    # No registry side effects: no fresh enrollment, no confirmation flip.
    stored = R.optics_for(SERIAL, "v1")
    assert [p["id"] for p in stored] == [stored_id]
    assert stored[0]["status"] == "candidate"


def test_fitted_carry_over_is_a_whitelist(cfg, monkeypatch):
    # Poison keys a stored profile could carry (FOV-derived narrow_joint,
    # a score, ...) must not leak into the fitted serving; only the three
    # whitelisted non-FOV fields cross over.
    R.record_measured(SERIAL, model="Insta360 X4", fw="v1")
    entry = R.record_optics(
        SERIAL,
        _prof(184.0, 186.5, deflare_poly=[1.0, 2.0], gain_default=[1.1],
              roll_b_deg=2.5, yaw_b_deg=9.9, narrow_joint=True,
              score=0.42, status="confirmed"),
        serial_known=True)
    stored_id = entry["optics"][-1]["id"]
    monkeypatch.setattr(S, "_frames", lambda source, times=None: [])
    prof, fresh = S.select_optics("clip.insv", SERIAL, "v1", True)
    assert prof["deflare_poly"] == [1.0, 2.0]
    assert prof["gain_default"] == [1.1]
    assert prof["roll_b_deg"] == 2.5
    # yaw_b_deg is whitelisted for carry-over but the fitted per-body
    # value wins for this serial over any stored yaw.
    assert prof["yaw_b_deg"] == 0.575
    for poison in ("narrow_joint", "score", "status", "fw"):
        assert poison not in prof
    assert prof["superseded_optics"] == [stored_id]
    assert fresh is False


def test_fitted_supersession_warns_with_ids(cfg, monkeypatch, capsys):
    R.record_measured(SERIAL, model="Insta360 X4", fw="v1")
    entry = R.record_optics(SERIAL, _prof(184.0, 186.5), serial_known=True)
    stored_id = entry["optics"][-1]["id"]
    monkeypatch.setattr(S, "_frames", lambda source, times=None: [])
    S.select_optics("clip.insv", SERIAL, "v1", True)
    out = capsys.readouterr().out
    assert "WARNING" in out
    assert stored_id in out


def test_other_serial_stored_profile_still_wins(cfg, fake_frames, monkeypatch):
    R.record_measured("OTHER1", model="Insta360 X4", fw="v1")
    R.record_optics("OTHER1", _prof(183.5, 183.5, label="glass"),
                    serial_known=True)
    monkeypatch.setattr(S, "fit", lambda A, B: (183.5, 183.5, (1.0, 5.0), []))
    prof, fresh = S.select_optics("clip.insv", "OTHER1", "v1", True)
    assert (prof["fov_a"], prof["fov_b"]) == (183.5, 183.5)
    assert prof.get("fov_source") == "stored"
    assert fresh is False


def test_fresh_hole_fallback_reports_default_source(cfg, fake_frames,
                                                    monkeypatch):
    R.record_measured("S9", model="Insta360 X4", fw="v1")
    monkeypatch.setattr(S, "fit", lambda A, B: (170.0, 170.0, (0.1, 5.0), []))
    prof, fresh = S.select_optics("clip.insv", "S9", "v1", True)
    assert (prof["fov_a"], prof["fov_b"]) == (185.6, 197.5)
    assert prof["fov_source"] == "default"
    assert fresh is True


def _fg(spec, monkeypatch, tmp_path, tone=None):
    monkeypatch.setattr(stitch_mod, "cache_dir", lambda: tmp_path)
    monkeypatch.setattr(stitch_mod, "mask_path",
                        lambda *a, **kw: tmp_path / "mask.png")
    fg, _ = stitch_mod.sphere_filtergraph(spec, (1.0, 1.0, 1.0), tone=tone)
    return fg


def test_serving_graphs_carry_the_plateau_pair(monkeypatch, tmp_path):
    plain = _fg(StitchSpec(), monkeypatch, tmp_path)
    assert "ih_fov=185.6" in plain and "iv_fov=185.6" in plain
    assert "ih_fov=197.5" in plain and "iv_fov=197.5" in plain
    tone = _fg(StitchSpec(), monkeypatch, tmp_path,
               tone=((1.0, 1.0, 1.0), (1.0, 1.0, 1.0)))
    assert "ih_fov=185.6" in tone and "ih_fov=197.5" in tone


def test_mask_cache_key_carries_the_plateau_pair(monkeypatch, tmp_path):
    monkeypatch.setattr(stitch_mod, "cache_dir", lambda: tmp_path)
    p = stitch_mod.mask_path(stitch_mod.LENS_FOV_A, 4.0, 256, 128,
                             stitch_mod.LENS_FOV_B)
    assert "_F185.6-197.5_" in p.name


def test_stitch_record_carries_pair_and_fov_source(monkeypatch, tmp_path):
    from steadycut.ingest.cameras.insta360_x4 import PROFILE as X4
    from steadycut.render.reframe import ControlPoint, render

    monkeypatch.setattr(stitch_mod, "cache_dir", lambda: tmp_path)
    monkeypatch.setattr(stitch_mod, "mask_path",
                        lambda *a, **kw: tmp_path / "mask.png")
    spec = StitchSpec(method="blend", gain=(1.0, 1.0, 1.0),
                      lens_fov_a=stitch_mod.FITTED_FOV_A,
                      lens_fov_b=stitch_mod.FITTED_FOV_B,
                      fov_source="fitted-pair",
                      superseded_optics=(f"{SERIAL}-cand-1",))
    render("dummy.insv", "out.mp4", [ControlPoint(t=0.0, fov=100.0)],
           geometry=X4.lens, stitch=spec, dry_run=True)
    rec = render.stitch_record
    assert rec["lens_fov"] == [185.6, 197.5]
    assert rec["fov_source"] == "fitted-pair"
    assert rec["superseded_optics"] == [f"{SERIAL}-cand-1"]
    # Non-fitted paths record an explicit empty list, never a stale id.
    render("dummy.insv", "out.mp4", [ControlPoint(t=0.0, fov=100.0)],
           geometry=X4.lens,
           stitch=StitchSpec(method="blend", gain=(1.0, 1.0, 1.0)),
           dry_run=True)
    assert render.stitch_record["superseded_optics"] == []


def test_cli_cert_records_fitted_pair_and_superseded(cfg, monkeypatch,
                                                    capsys):
    """Drive main() hermetically to the written certificate.

    identify is faked (trailer serial = the fitted body), --pitch makes
    framing manual, and the pipeline stages are doubled at the module
    main() imports them from; render_path runs the real reframe dry-run
    so the stitch record main() copies is the production one. The seam
    and leveling blocks fail soft on the fake source by design.
    """
    import json
    from dataclasses import replace as dc_replace
    from pathlib import Path
    from types import SimpleNamespace

    from steadycut.core import pipeline as P
    from steadycut.ingest.cameras.insta360_x4 import PROFILE as X4
    from steadycut.ingest.cameras.profiles import AxisMap
    import steadycut.metrics.level as level_mod
    from steadycut.render.reframe import ControlPoint, render
    from steadycut.steadycut import main

    R.record_measured(SERIAL, model="Insta360 X4", fw="v1")
    entry = R.record_optics(SERIAL, _prof(184.0, 186.5), serial_known=True)
    stored_id = entry["optics"][-1]["id"]

    profile = dc_replace(X4, axis_map=AxisMap(yaw=(1, -1), pitch=(2, -1),
                                              roll=(0, -1)))
    monkeypatch.setattr(
        R, "identify",
        lambda path, hint=None, reseed=False: {
            "status": "ok", "via": "trailer", "serial": SERIAL,
            "model": "Insta360 X4", "profile": profile, "fw": "v1"})

    def fake_render_path(spec, pts, staged, preset=None):
        # Real dry-run record from the spec main() built (this is where
        # prof -> StitchSpec plumbing shows); the bake itself is the
        # double's job.
        render(str(spec.source), str(staged),
               [ControlPoint(t=0.0, fov=100.0)], geometry=X4.lens,
               stitch=spec.stitch, dry_run=True)
        Path(staged).write_bytes(b"fake render")

    monkeypatch.setattr(P, "measure_sync", lambda *a, **k: SimpleNamespace(
        lag_ms=0.0, r_best=1.0, r_thresh=0.1))
    monkeypatch.setattr(P, "build_gyro_path", lambda *a, **k: [])
    monkeypatch.setattr(P, "render_path", fake_render_path)
    monkeypatch.setattr(P, "track_far", lambda *a, **k: SimpleNamespace(
        deltas=np.zeros((3, 3))))
    monkeypatch.setattr(P, "gyro_pitch_per_frame", lambda *a, **k: np.zeros(3))
    monkeypatch.setattr(P, "correlate", lambda *a, **k: 0.0)
    monkeypatch.setattr(P, "plate_scale", lambda fov: (1.0, 1.0))
    monkeypatch.setattr(P, "render_constant",
                        lambda spec, raw: Path(raw).write_bytes(b"raw"))
    monkeypatch.setattr(P, "far_field_score", lambda *a, **k: {
        "jitter_px": 1.0, "rms_px": 1.0})
    monkeypatch.setattr(P, "roll_score", lambda *a, **k: {
        "mean_abs_deg_per_frame": 0.0, "rms_deg_per_frame": 0.0})
    monkeypatch.setattr(level_mod, "level_score", lambda *a, **k: {})

    src = cfg / "x.insv"
    src.write_bytes(b"fake")
    out = cfg / "clip.mp4"
    rc = main([str(src), "--start", "0", "--dur", "1", "--pitch", "0",
               "--no-level", "--no-2d", "--out", str(out)])
    assert rc == 0
    out_text = capsys.readouterr().out
    assert "WARNING" in out_text and stored_id in out_text

    cert = json.loads(out.with_suffix(".cert.json").read_text())
    optics = cert["optics"]
    assert optics["id"] is None
    assert optics["fov_source"] == "fitted-pair"
    assert optics["lens_fov_a"] == 185.6
    assert optics["lens_fov_b"] == 197.5
    assert optics["superseded_optics"] == [stored_id]
    assert optics["roll_b_deg"] == 1.34
    assert optics["yaw_b_deg"] == 0.575
    # The stitch record main() copied into the same cert agrees.
    assert cert["stitch"]["superseded_optics"] == [stored_id]
    assert cert["stitch"]["yaw_b_deg"] == 0.575
    assert cert["stitch"]["fov_source"] == "fitted-pair"
