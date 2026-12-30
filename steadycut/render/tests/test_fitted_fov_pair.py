"""Pins for per-body FITTED optics profiles (store/served generically).

A fitted profile is per-body data stored in the body's registry entry
(registry.record_fitted_optics, marker "fitted": True): its fitted FOV
pair (effective v360 registration parameters, not physical FOVs), its
fitted B-lens roll/yaw deltas and its rim onsets. optics_select serves
it directly for that body -- no serial, value or gate lives in code --
while bodies without a fitted entry serve stored/fresh profiles or the
model profile's nominal pair. Code defaults carry the model nominal
pair, never a fitted value.

Hermetic: synthetic serial and synthetic fitted values (deliberately
neither the model pair nor any real body's), fixture registry in a tmp
XDG dir, footage extraction and the fresh grid fit monkeypatched out,
no camera media, never the real ~/.config.
"""
import numpy as np
import pytest

from steadycut.ingest.cameras import registry as R
from steadycut.ingest.cameras.insta360_x4 import PROFILE as X4
import steadycut.render.optics_select as S
import steadycut.render.stitch as stitch_mod
from steadycut.render.stitch import StitchSpec

SERIAL = "SYNTHFIT01"
FA, FB = 191.5, 193.25        # synthetic fitted pair (fixture data)
ROLL, YAW = 2.1, -0.9         # synthetic fitted deltas (fixture data)
MODEL_FA, MODEL_FB = X4.lens.fov_pair()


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


def _fitted(serial=SERIAL, **kw):
    d = {"fov_a": FA, "fov_b": FB, "fw": "v1", "status": "confirmed",
         "roll_b_deg": ROLL, "yaw_b_deg": YAW,
         "rim_onset_a_deg": 90.0, "rim_onset_b_deg": 98.0}
    d.update(kw)
    return d


def test_spec_defaults_are_the_model_nominal_pair():
    s = StitchSpec()
    assert (s.lens_fov_a, s.lens_fov_b) == (MODEL_FA, MODEL_FB)
    assert (stitch_mod.LENS_FOV_A, stitch_mod.LENS_FOV_B) == (MODEL_FA,
                                                             MODEL_FB)
    assert (s.roll_b_deg, s.yaw_b_deg, s.seam_bias_deg) == (0.0, 0.0, 0.0)


def test_no_fitted_constants_or_serial_gates_in_stitch():
    for name in ("FITTED_FOV_A", "FITTED_FOV_B", "FITTED_FOV_SERIAL",
                 "ROLL_B_DEG", "ROLL_B_SERIAL", "YAW_B_DEG",
                 "YAW_B_SERIAL"):
        assert not hasattr(stitch_mod, name), name


def test_synthetic_fitted_pair_is_full_globe():
    from steadycut.render.sphere_maps import full_globe_ok
    ok, joint = full_globe_ok(FA, FB)
    assert ok
    assert joint > 0


def test_fitted_profile_serves_directly_over_stored(cfg, monkeypatch):
    R.record_measured(SERIAL, model="Insta360 X4", fw="v1")
    entry = R.record_optics(SERIAL, _prof(184.0, 186.5), serial_known=True)
    stored_id = entry["optics"][-1]["id"]
    fitted_entry = R.record_fitted_optics(
        SERIAL, _fitted(), supersedes=[stored_id])
    fitted_id = fitted_entry["optics"][-1]["id"]

    def _boom(source, times=None):
        raise AssertionError("fitted profile must serve without frames")

    monkeypatch.setattr(S, "_frames", _boom)
    prof, fresh = S.select_optics("clip.insv", SERIAL, "v1", True)
    assert (prof["fov_a"], prof["fov_b"]) == (FA, FB)
    assert prof["fov_source"] == "stored-fitted"
    assert prof["id"] == fitted_id
    assert prof["superseded_optics"] == [stored_id]
    assert prof["roll_b_deg"] == ROLL
    assert prof["yaw_b_deg"] == YAW
    assert fresh is False
    # Selection itself has no registry side effects.
    stored = R.optics_for(SERIAL, "v1")
    assert [q["id"] for q in stored] == [stored_id, fitted_id]
    assert stored[0]["status"] == "superseded"
    assert stored[1]["status"] == "confirmed"


def test_newest_fitted_entry_serves_over_older_un_superseded(cfg, monkeypatch):
    # record_fitted_optics appends fitted-2 for a different pair and
    # supersedes only profiles its caller names, so fitted-1 stays
    # "confirmed" in the registry; selection must still serve the most
    # recently recorded fitted entry, not stale fitted[0].
    R.record_measured(SERIAL, model="Insta360 X4", fw="v1")
    first_entry = R.record_fitted_optics(SERIAL, _fitted())
    first_id = first_entry["optics"][-1]["id"]
    second_entry = R.record_fitted_optics(
        SERIAL, _fitted(fov_a=188.0, fov_b=190.5, roll_b_deg=0.4,
                        yaw_b_deg=0.3))
    second_id = second_entry["optics"][-1]["id"]
    assert (first_id, second_id) == (f"{SERIAL}-fitted-1",
                                     f"{SERIAL}-fitted-2")

    def _boom(source, times=None):
        raise AssertionError("fitted profile must serve without frames")

    monkeypatch.setattr(S, "_frames", _boom)
    prof, fresh = S.select_optics("clip.insv", SERIAL, "v1", True)
    assert prof["id"] == second_id
    assert (prof["fov_a"], prof["fov_b"]) == (188.0, 190.5)
    assert (prof["roll_b_deg"], prof["yaw_b_deg"]) == (0.4, 0.3)
    assert prof["fov_source"] == "stored-fitted"
    # superseded_optics lists every other stored id; the older fitted
    # entry keeps its registry status (nothing superseded it there).
    assert prof["superseded_optics"] == [first_id]
    assert fresh is False
    stored = {q["id"]: q for q in R.optics_for(SERIAL, "v1")}
    assert stored[first_id]["status"] == "confirmed"
    assert stored[second_id]["status"] == "confirmed"

    # A-B-A: re-recording the first pair with fresh roll/yaw updates
    # fitted-1 in place but moves it to the end, so the re-recorded
    # entry is now the most recently recorded fitted entry and serves
    # ahead of the stale fitted-2, whose values stay on disk untouched.
    R.record_fitted_optics(SERIAL, _fitted(roll_b_deg=3.0, yaw_b_deg=0.9))
    prof, fresh = S.select_optics("clip.insv", SERIAL, "v1", True)
    assert prof["id"] == first_id
    assert (prof["fov_a"], prof["fov_b"]) == (FA, FB)
    assert (prof["roll_b_deg"], prof["yaw_b_deg"]) == (3.0, 0.9)
    assert prof["fov_source"] == "stored-fitted"
    assert prof["superseded_optics"] == [second_id]
    assert fresh is False
    stored_order = R.optics_for(SERIAL, "v1")
    assert [q["id"] for q in stored_order] == [second_id, first_id]
    assert stored_order[-1]["roll_b_deg"] == 3.0


def test_fitted_carry_over_is_deflare_gain_only(cfg, monkeypatch):
    # Poison keys on the superseded candidate (FOV-derived narrow_joint,
    # a score, its own roll/yaw) must not leak into the fitted serving;
    # only deflare_poly / gain_default cross over when the fitted entry
    # lacks them.
    R.record_measured(SERIAL, model="Insta360 X4", fw="v1")
    entry = R.record_optics(
        SERIAL,
        _prof(184.0, 186.5, deflare_poly=[1.0, 2.0], gain_default=[1.1],
              roll_b_deg=2.5, yaw_b_deg=9.9, narrow_joint=True,
              score=0.42),
        serial_known=True)
    stored_id = entry["optics"][-1]["id"]
    R.record_fitted_optics(SERIAL, _fitted(), supersedes=[stored_id])
    monkeypatch.setattr(S, "_frames", lambda source, times=None: [])
    prof, fresh = S.select_optics("clip.insv", SERIAL, "v1", True)
    assert prof["deflare_poly"] == [1.0, 2.0]
    assert prof["gain_default"] == [1.1]
    assert prof["roll_b_deg"] == ROLL
    assert prof["yaw_b_deg"] == YAW
    for poison in ("narrow_joint", "score"):
        assert poison not in prof
    assert prof["superseded_optics"] == [stored_id]
    assert fresh is False


def test_fitted_supersession_warns_with_ids(cfg, monkeypatch, capsys):
    R.record_measured(SERIAL, model="Insta360 X4", fw="v1")
    entry = R.record_optics(SERIAL, _prof(184.0, 186.5), serial_known=True)
    stored_id = entry["optics"][-1]["id"]
    R.record_fitted_optics(SERIAL, _fitted(), supersedes=[stored_id])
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


def test_fresh_hole_fallback_reports_model_source(cfg, fake_frames,
                                                  monkeypatch):
    R.record_measured("S9", model="Insta360 X4", fw="v1")
    monkeypatch.setattr(S, "fit", lambda A, B: (170.0, 170.0, (0.1, 5.0), []))
    prof, fresh = S.select_optics("clip.insv", "S9", "v1", True)
    assert (prof["fov_a"], prof["fov_b"]) == (MODEL_FA, MODEL_FB)
    assert prof["fov_source"] == "model-fallback"
    assert fresh is True


def _fg(spec, monkeypatch, tmp_path, tone=None):
    monkeypatch.setattr(stitch_mod, "cache_dir", lambda: tmp_path)
    monkeypatch.setattr(stitch_mod, "mask_path",
                        lambda *a, **kw: tmp_path / "mask.png")
    fg, _ = stitch_mod.sphere_filtergraph(spec, (1.0, 1.0, 1.0), tone=tone)
    return fg


def test_serving_graphs_carry_the_model_pair_by_default(monkeypatch,
                                                        tmp_path):
    plain = _fg(StitchSpec(), monkeypatch, tmp_path)
    assert f"ih_fov={MODEL_FA:g}" in plain and f"iv_fov={MODEL_FA:g}" in plain
    assert f"ih_fov={MODEL_FB:g}" in plain and f"iv_fov={MODEL_FB:g}" in plain
    tone = _fg(StitchSpec(), monkeypatch, tmp_path,
               tone=((1.0, 1.0, 1.0), (1.0, 1.0, 1.0)))
    assert f"ih_fov={MODEL_FA:g}" in tone and f"ih_fov={MODEL_FB:g}" in tone


def test_mask_cache_key_carries_the_pair_given(monkeypatch, tmp_path):
    monkeypatch.setattr(stitch_mod, "cache_dir", lambda: tmp_path)
    p = stitch_mod.mask_path(FA, 4.0, 256, 128, FB)
    assert f"_F{FA:g}-{FB:g}_" in p.name


def test_stitch_record_carries_pair_and_fov_source(monkeypatch, tmp_path):
    from steadycut.ingest.cameras.insta360_x4 import PROFILE as X4
    from steadycut.render.reframe import ControlPoint, render

    monkeypatch.setattr(stitch_mod, "cache_dir", lambda: tmp_path)
    monkeypatch.setattr(stitch_mod, "mask_path",
                        lambda *a, **kw: tmp_path / "mask.png")
    spec = StitchSpec(method="blend", gain=(1.0, 1.0, 1.0),
                      lens_fov_a=FA, lens_fov_b=FB,
                      fov_source="stored-fitted",
                      superseded_optics=(f"{SERIAL}-cand-1",))
    render("dummy.insv", "out.mp4", [ControlPoint(t=0.0, fov=100.0)],
           geometry=X4.lens, stitch=spec, dry_run=True)
    rec = render.stitch_record
    assert rec["lens_fov"] == [FA, FB]
    assert rec["fov_source"] == "stored-fitted"
    assert rec["superseded_optics"] == [f"{SERIAL}-cand-1"]
    # Non-fitted paths record an explicit empty list, never a stale id.
    render("dummy.insv", "out.mp4", [ControlPoint(t=0.0, fov=100.0)],
           geometry=X4.lens,
           stitch=StitchSpec(method="blend", gain=(1.0, 1.0, 1.0)),
           dry_run=True)
    assert render.stitch_record["superseded_optics"] == []
    assert render.stitch_record["fov_source"] == "model-fallback"
    # An explicit spec pair lacking fov_source certs as "spec", not as
    # the model fallback it did not come from.
    render("dummy.insv", "out.mp4", [ControlPoint(t=0.0, fov=100.0)],
           geometry=X4.lens,
           stitch=StitchSpec(method="blend", gain=(1.0, 1.0, 1.0),
                             lens_fov_a=FA, lens_fov_b=FB),
           dry_run=True)
    assert render.stitch_record["fov_source"] == "spec"


def test_cli_cert_records_fitted_profile_and_superseded(cfg, monkeypatch,
                                                       capsys):
    """Drive main() hermetically to the written certificate.

    identify is faked (trailer serial = the synthetic fitted body),
    --pitch makes framing manual, and the pipeline stages are doubled at
    the module main() imports them from; render_path runs the real
    reframe dry-run so the stitch record main() copies is the
    production one. The seam and leveling blocks fail soft on the fake
    source by design.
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
    fitted_entry = R.record_fitted_optics(
        SERIAL, _fitted(), supersedes=[stored_id])
    fitted_id = fitted_entry["optics"][-1]["id"]

    profile = dc_replace(X4, axis_map=AxisMap(yaw=(1, -1), pitch=(2, -1),
                                              roll=(0, -1)))
    monkeypatch.setattr(
        R, "identify",
        lambda path, hint=None, reseed=False: {
            "status": "ok", "via": "trailer", "serial": SERIAL,
            "model": "Insta360 X4", "profile": profile, "fw": "v1"})

    def fake_render_path(spec, pts, staged, preset=None,
                       horizon_lock=False, horizon_pred_up=None,
                       horizon_coverage=None, shift_lens=False,
                       shift_lens_coverage=None, shift_lens_alpha=1.0,
                       shift_lens_coverage_taper=None):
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
    assert optics["id"] == fitted_id
    assert optics["fov_source"] == "stored-fitted"
    assert optics["lens_fov_a"] == FA
    assert optics["lens_fov_b"] == FB
    assert optics["superseded_optics"] == [stored_id]
    assert optics["roll_b_deg"] == ROLL
    assert optics["yaw_b_deg"] == YAW
    # The stitch record main() copied into the same cert agrees.
    assert cert["stitch"]["superseded_optics"] == [stored_id]
    assert cert["stitch"]["yaw_b_deg"] == YAW
    assert cert["stitch"]["fov_source"] == "stored-fitted"
