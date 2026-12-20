"""Pins for the derived seam-azimuth bias (seam_bias_deg).

Sign convention (delivered frame): positive bias moves seam512
+bias_px and seam1536 -bias_px at build width -- both seams toward
lens A's territory -- so delivered A incidence at the seam falls
to 90-bias and B rises to 90+bias. The bias is DERIVED per body
from measured rim-fringe onsets carried in the body's optics
profile (rim_onset_a_deg / rim_onset_b_deg) plus the served FOV
pair (sphere_maps.derive_seam_bias_deg): centre the bias in the
clean window between the onsets, intersected with the
coverage-safe range; no clean window (or no onsets) derives 0.
No per-body value or serial lives in code for the bias.

Hermetic: synthetic grids/fixtures only, no camera media, tmp
XDG config only (never the real registry). Cache dirs are
isolated per test. Default 0 must stay bit-identical to the
pre-bias masks/graphs; a bias outside the coverage-safe range
for the FOV pair must refuse loudly.
"""
import shutil
import subprocess

import numpy as np
import pytest

import steadycut.render.optics_select as S
import steadycut.render.stitch as stitch_mod
from steadycut.ingest.cameras import registry as R
from steadycut.render.sphere_maps import (blend_weight, check_seam_bias,
                                          derive_seam_bias_deg,
                                          lens_geometry, offset_polylines,
                                          routed_weight,
                                          seam_bias_limits_deg,
                                          seam_bias_px)
from steadycut.render.stitch import StitchSpec
from steadycut.ingest.cameras.insta360_x4 import PROFILE as _X4

MODEL_FA, MODEL_FB = _X4.lens.fov_pair()

# Synthetic fitted body (fixture data): derivation is generic over
# any body's fitted profile; no serial or fitted value lives in code.
SERIAL = "SYNTHBIAS01"
FIT_FA, FIT_FB = 192.0, 196.0      # synthetic fitted pair fixture
FIT_ROLL, FIT_YAW = 2.1, 0.7       # synthetic fitted deltas fixture
_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None,
                             reason="ffmpeg required for v360 probes")

_PLAIN = (f"[0:v]v360=input=fisheye:output=e:ih_fov={MODEL_FA:g}"
          f":iv_fov={MODEL_FA:g}:w=2048:h=1024,format=yuv444p[c];"
          f"[1:v]v360=input=fisheye:output=e:ih_fov={MODEL_FB:g}"
          f":iv_fov={MODEL_FB:g}:yaw=180:w=2048:h=1024,format=yuv444p[d];"
          "[2:v]format=gbrp[e];[c][d][e]maskedmerge,format=yuv444p[s]")


@pytest.fixture
def cfg(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    return tmp_path


def _isolate_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(stitch_mod, "cache_dir", lambda: tmp_path)


def _crossing(row, near):
    x = np.arange(near - 80, near + 81)
    seg = row[near - 80:near + 81]
    return float(x[np.argmin(np.abs(seg - 0.5))])


def test_default_bias_zero_and_no_code_literal():
    assert StitchSpec().seam_bias_deg == 0.0
    assert not hasattr(stitch_mod, "FITTED_FOV_SERIAL")
    # Generic derivation only: a spec built without the CLI profile
    # derivation is unbiased, whatever body it later serves.
    assert seam_bias_px(3.0, 2048) == pytest.approx(17.0667, abs=1e-3)


def test_derive_centres_clean_window():
    # Wide-B pair, B onset later: centre (97.0-91.2)/2 = 2.9.
    assert derive_seam_bias_deg(185.6, 197.5, 91.2, 97.0) == \
        pytest.approx(2.9, abs=1e-9)


def test_derive_missing_onsets_zero():
    assert derive_seam_bias_deg(185.6, 197.5, None, 97.0) == 0.0
    assert derive_seam_bias_deg(185.6, 197.5, 91.2, None) == 0.0
    assert derive_seam_bias_deg(185.6, 197.5, None, None) == 0.0
    assert S.derive_seam_bias({"fov_a": 185.6, "fov_b": 197.5}) == 0.0


def test_derive_equal_fov_window_shut_zero():
    # Equal FOVs: coverage leaves < ramp-half headroom, the clean
    # window is empty even with asymmetric onsets -> bias 0.
    assert derive_seam_bias_deg(185.6, 185.6, 91.2, 97.0) == 0.0
    assert derive_seam_bias_deg(185.6, 185.6, 95.0, 95.0) == 0.0


def test_derive_flipped_onsets_negative():
    # Smaller-onset lens is B (and B is the narrow lens): sign flips.
    assert derive_seam_bias_deg(197.5, 185.6, 97.0, 91.2) == \
        pytest.approx(-2.9, abs=1e-9)


def test_derive_clamps_at_window_edge():
    # Centre 11.9 deg lies past the coverage-safe hi (6.75): clamp
    # to the interior edge (hi - 0.25 inset).
    assert derive_seam_bias_deg(185.6, 197.5, 91.2, 115.0) == \
        pytest.approx(6.5, abs=1e-9)


def test_derive_ignores_stored_seam_bias_field():
    prof = {"fov_a": 185.6, "fov_b": 197.5, "seam_bias_deg": 9.9}
    assert S.derive_seam_bias(prof) == 0.0
    prof.update({"rim_onset_a_deg": 91.2, "rim_onset_b_deg": 97.0})
    assert S.derive_seam_bias(prof) == pytest.approx(2.9, abs=1e-9)


def test_bias_zero_bit_identical():
    w0, v0 = blend_weight(512, 256, 4.0, 185.6, 197.5)
    w0e, v0e = blend_weight(512, 256, 4.0, 185.6, 197.5, seam_bias_deg=0.0)
    assert np.array_equal(w0, w0e) and np.array_equal(v0, v0e)
    r0, _ = routed_weight(512, 256, 4.0, 185.6, 197.5)
    assert np.array_equal(w0, r0)
    mp = {128: np.full(256, 128.0), 384: np.full(256, 384.0)}
    rp0, _ = routed_weight(512, 256, 4.0, 185.6, 197.5, polylines=mp)
    rp0e, _ = routed_weight(512, 256, 4.0, 185.6, 197.5, polylines=mp,
                            seam_bias_deg=0.0)
    assert np.array_equal(rp0, rp0e)
    # meridian polylines reproduce blend at bias 0 (pre-existing pin)
    mb, _ = blend_weight(512, 256, 4.0, 185.6, 197.5)
    assert np.array_equal(rp0, mb)


def test_bias3_crossings_shift_per_seam_signs():
    w3, _ = blend_weight(2048, 1024, 4.0, 185.6, 197.5, seam_bias_deg=3.0)
    px = seam_bias_px(3.0, 2048)
    for row in (0, 512, 1023):
        assert _crossing(w3[row], 512) == pytest.approx(512 + px, abs=1.0)
        assert _crossing(w3[row], 1536) == pytest.approx(1536 - px, abs=1.0)
    # routed meridian polylines land on the same biased centres
    polys = {512: np.full(1024, 512.0), 1536: np.full(1024, 1536.0)}
    rp, _ = routed_weight(2048, 1024, 4.0, 185.6, 197.5, polylines=polys,
                          seam_bias_deg=3.0)
    assert _crossing(rp[512], 512) == pytest.approx(512 + px, abs=1.0)
    assert _crossing(rp[512], 1536) == pytest.approx(1536 - px, abs=1.0)
    # ramp monotone across each biased centre on the equator row
    for c, dec in ((512 + px, True), (1536 - px, False)):
        seg = w3[512, int(c) - 25:int(c) + 26]
        if dec:
            assert np.all(np.diff(seg) <= 1e-6)
        else:
            assert np.all(np.diff(seg) >= -1e-6)


def test_bias3_delivered_incidence_and_ramp_edges():
    # Delivered frame (stitch._delivered_incidence): A axis at w/2.
    ia, ib = stitch_mod._delivered_incidence(2048, 1024)
    px = int(round(seam_bias_px(3.0, 2048)))
    for x in (512 + px, 1536 - px):
        assert np.degrees(ia[512, x]) == pytest.approx(87.0, abs=0.15)
        assert np.degrees(ib[512, x]) == pytest.approx(93.0, abs=0.15)
    # Ramp-edge incidences stay outside both measured fringe onsets
    # (A 91.2, B 97.0) at the fitted pair: A max 90-3+2=89, B 90+3+2=95.
    w3, _ = blend_weight(2048, 1024, 4.0, 185.6, 197.5, seam_bias_deg=3.0)
    ramp = (w3 > 0) & (w3 < 1)
    # pole rows pin both incidences at 90 deg whatever the bias (and
    # 90 < both onsets), so the edge pins use the non-polar band
    band = np.zeros_like(ramp)
    band[256:768] = True
    ramp_band = ramp & band
    assert np.degrees(ia[ramp_band]).max() < 91.2
    assert np.degrees(ib[ramp_band]).max() < 97.0
    assert np.degrees(ia[ramp_band]).max() == pytest.approx(89.0, abs=0.3)
    assert np.degrees(ib[ramp_band]).max() == pytest.approx(95.0, abs=0.3)


def test_bias3_coverage_invariant():
    for bias in (0.0, 3.0):
        _, valid = blend_weight(512, 256, 4.0, 185.6, 197.5,
                                seam_bias_deg=bias)
        assert valid.all(), bias  # union gaps: none at fitted pair
    # every ramp pixel is inside BOTH delivered lenses at bias 3
    g = lens_geometry(512, 256, 185.6, 197.5)
    both = (g["inc_b"] <= np.radians(185.6) / 2) & \
           (g["inc_a"] <= np.radians(197.5) / 2)
    w3, _ = blend_weight(512, 256, 4.0, 185.6, 197.5, seam_bias_deg=3.0)
    ramp = (w3 > 0) & (w3 < 1)
    assert ramp.any()
    assert not (ramp & ~both).any()


def test_bias_guard_refuses_out_of_coverage():
    lo, hi = seam_bias_limits_deg(185.6, 197.5, 4.0)
    assert (lo, hi) == pytest.approx((-0.8, 6.75))
    elo, ehi = seam_bias_limits_deg(185.6, 185.6, 4.0)
    assert (elo, ehi) == pytest.approx((-0.8, 0.8))
    check_seam_bias(185.6, 197.5, 4.0, 3.0)  # fitted dose passes
    check_seam_bias(185.6, 185.6, 4.0, 0.0)  # zero always passes
    for fa, fb, bias in ((185.6, 185.6, 3.0), (185.6, 197.5, 7.0),
                         (185.6, 197.5, -1.0), (185.6, 185.6, -3.0)):
        with pytest.raises(ValueError, match="coverage-safe"):
            blend_weight(256, 128, 4.0, fa, fb, seam_bias_deg=bias)
        with pytest.raises(ValueError, match="coverage-safe"):
            routed_weight(256, 128, 4.0, fa, fb, seam_bias_deg=bias)
        with pytest.raises(ValueError, match="coverage-safe"):
            check_seam_bias(fa, fb, 4.0, bias)


def test_offset_polylines_signs_immutable_none():
    polys = {512: np.full(8, 510.0), 1536: np.full(8, 1540.0)}
    out = offset_polylines(polys, 3.0, 2048)
    px = seam_bias_px(3.0, 2048)
    assert out[512][0] == pytest.approx(510.0 + px)
    assert out[1536][0] == pytest.approx(1540.0 - px)
    assert polys[512][0] == 510.0 and polys[1536][0] == 1540.0
    assert offset_polylines(polys, 0.0, 2048)[512][0] == 510.0
    assert offset_polylines(None, 3.0, 2048) is None


def test_cache_tokens_and_mask_names(tmp_path, monkeypatch):
    _isolate_cache(tmp_path, monkeypatch)
    assert stitch_mod._seam_bias_token(0.0) == ""
    assert stitch_mod._seam_bias_token(3.0) == "_seambias3"
    m0 = stitch_mod.mask_path(FIT_FA, 4.0, 256, 128, FIT_FB)
    assert m0.name == f"mask_v2_F{FIT_FA:g}-{FIT_FB:g}_R4_256x128_rim92.png"
    m1 = stitch_mod.mask_path(FIT_FA, 4.0, 256, 128, FIT_FB,
                              seam_bias_deg=3.0)
    assert m1.name == (f"mask_v2_F{FIT_FA:g}-{FIT_FB:g}_R4_256x128_rim92"
                       "_seambias3.png")
    assert m1 != m0 and m1.exists()
    # out-of-coverage bias refuses before any file is written
    with pytest.raises(ValueError, match="coverage-safe"):
        stitch_mod.mask_path(185.6, 4.0, 256, 128, 185.6,
                             seam_bias_deg=3.0)
    assert not list(tmp_path.glob("*185.6-185.6*seambias*"))
    # leveling + flow-delta keys, probe identity
    delta = np.zeros((64, 128, 3), np.float32)
    p0, _ = stitch_mod.sphere_delta_to_lens(StitchSpec(), delta, size=180)
    p1, _ = stitch_mod.sphere_delta_to_lens(
        StitchSpec(seam_bias_deg=3.0, lens_fov_a=FIT_FA,
                   lens_fov_b=FIT_FB), delta, size=180)
    assert "_seambias" not in p0.name and "_seambias3" in p1.name
    pp0, _, cert0 = stitch_mod.leveling_frames(
        StitchSpec(), {512: [6.0, 0.0, 0.0]}, size=180)
    pp1, _, cert1 = stitch_mod.leveling_frames(
        StitchSpec(seam_bias_deg=3.0, lens_fov_a=FIT_FA,
                   lens_fov_b=FIT_FB), {512: [6.0, 0.0, 0.0]}, size=180)
    assert "_seambias" not in pp0.name and "_seambias3" in pp1.name
    assert cert0["seam_bias_deg"] == 0.0
    assert cert1["seam_bias_deg"] == 3.0
    src = tmp_path / "clip.insv"
    src.write_bytes(b"x" * 64)
    k0 = stitch_mod._probe_cache_key(str(src), StitchSpec(), (1, 1, 1),
                                     0.0, (1024, 512), 92)
    k1 = stitch_mod._probe_cache_key(
        str(src), StitchSpec(seam_bias_deg=3.0, lens_fov_a=FIT_FA,
                             lens_fov_b=FIT_FB), (1, 1, 1), 0.0,
        (1024, 512), 92)
    assert k0 is not None and k0 != k1


def test_segment_info_and_mask_carry_bias(tmp_path, monkeypatch):
    _isolate_cache(tmp_path, monkeypatch)
    spec = StitchSpec(seam_bias_deg=3.0, lens_fov_a=FIT_FA,
                      lens_fov_b=FIT_FB)
    mask, info = stitch_mod.segment_trim_masks(
        str(tmp_path / "clip.insv"), spec, (1.0, 1.0, 1.0), 0.0, None,
        "30", sphere_size=(256, 128))
    assert info["seam_bias_deg"] == 3.0
    assert "_seambias3" in mask.name


def test_serving_graph_unchanged_mask_kwarg_passed(tmp_path, monkeypatch):
    _isolate_cache(tmp_path, monkeypatch)
    seen = {}

    def fake_mask(*a, **kw):
        seen.update(kw)
        return tmp_path / "mask.png"

    monkeypatch.setattr(stitch_mod, "mask_path", fake_mask)
    fg0, _ = stitch_mod.sphere_filtergraph(StitchSpec(), (1.0, 1.0, 1.0))
    assert fg0 == _PLAIN
    assert seen.get("seam_bias_deg", 0.0) == 0.0
    fg3, _ = stitch_mod.sphere_filtergraph(
        StitchSpec(seam_bias_deg=3.0), (1.0, 1.0, 1.0))
    # bias moves mask content only; the graph spelling is unchanged
    assert fg3 == _PLAIN
    assert seen["seam_bias_deg"] == 3.0


def test_routed_mask_file_content_crossing(tmp_path, monkeypatch):
    cv2 = pytest.importorskip("cv2")
    _isolate_cache(tmp_path, monkeypatch)
    polys = {128: np.full(128, 128.0), 384: np.full(128, 384.0)}
    m = stitch_mod.mask_path(185.6, 4.0, 512, 128, 197.5,
                             polylines=polys, rim_trim_bin=None,
                             seam_bias_deg=3.0)
    img = cv2.imread(str(m), cv2.IMREAD_GRAYSCALE)
    assert img is not None
    px = seam_bias_px(3.0, 512)
    assert _crossing(img[64].astype(float) / 255.0, 128) == \
        pytest.approx(128 + px, abs=1.5)


def _dot_frame(tmp_path):
    cv2 = pytest.importorskip("cv2")
    black = tmp_path / "a.png"
    bimg = tmp_path / "b.png"
    cv2.imwrite(str(black), np.zeros((720, 1280, 3), np.uint8))
    b = np.zeros((720, 1280, 3), np.uint8)
    b[300:420, 580:700] = 255
    cv2.imwrite(str(bimg), b)
    return black, bimg


@_ffmpeg
def test_stills_filename_bias_token(tmp_path, monkeypatch):
    _isolate_cache(tmp_path, monkeypatch)
    black, bimg = _dot_frame(tmp_path)
    syn = tmp_path / "syn.mkv"
    subprocess.run(["ffmpeg", "-hide_banner", "-v", "error", "-y",
                    "-i", str(black), "-i", str(bimg),
                    "-map", "0:v", "-map", "1:v", "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", "-frames:v", "1", str(syn)],
                   check=True)
    d0 = stitch_mod.sphere_still(
        str(syn), StitchSpec(deflare_scale=(0.0, 0.0)), 0.0,
        gain=(1.0, 1.0, 1.0), sphere_size=(512, 256))
    assert "_seambias" not in d0.name
    d1 = stitch_mod.sphere_still(
        str(syn), StitchSpec(seam_bias_deg=3.0, deflare_scale=(0.0, 0.0),
                             lens_fov_a=FIT_FA, lens_fov_b=FIT_FB),
        0.0, gain=(1.0, 1.0, 1.0), sphere_size=(512, 256))
    assert "_seambias3" in d1.name


def test_reframe_stitch_record_bias_field(tmp_path, monkeypatch):
    from steadycut.ingest.cameras.insta360_x4 import PROFILE as X4
    from steadycut.render.reframe import ControlPoint, render

    monkeypatch.setattr(stitch_mod, "cache_dir", lambda: tmp_path)
    monkeypatch.setattr(stitch_mod, "mask_path",
                        lambda *a, **kw: tmp_path / "mask.png")
    render("dummy.insv", "out.mp4", [ControlPoint(t=0.0, fov=100.0)],
           geometry=X4.lens,
           stitch=StitchSpec(method="blend", gain=(1.0, 1.0, 1.0),
                             seam_bias_deg=3.0), dry_run=True)
    assert render.stitch_record["seam_bias_deg"] == 3.0
    render("dummy.insv", "out.mp4", [ControlPoint(t=0.0, fov=100.0)],
           geometry=X4.lens,
           stitch=StitchSpec(method="blend", gain=(1.0, 1.0, 1.0)),
           dry_run=True)
    assert render.stitch_record["seam_bias_deg"] == 0.0


def _prof(fa, fb, **kw):
    d = {"fov_a": fa, "fov_b": fb, "fw": "v1"}
    d.update(kw)
    return d


def test_fitted_profile_carries_onsets_derives_bias(cfg, monkeypatch):
    R.record_measured(SERIAL, model="Insta360 X4", fw="v1")
    entry = R.record_optics(
        SERIAL,
        _prof(184.0, 186.5, seam_bias_deg=9.9, yaw_b_deg=9.9,
              narrow_joint=True, score=0.42, status="confirmed"),
        serial_known=True)
    stored_id = entry["optics"][-1]["id"]
    R.record_fitted_optics(
        SERIAL, {"fov_a": FIT_FA, "fov_b": FIT_FB, "fw": "v1",
                 "status": "confirmed", "roll_b_deg": FIT_ROLL,
                 "yaw_b_deg": FIT_YAW}, supersedes=[stored_id])
    R.record_rim_onsets(SERIAL, 91.2, 97.0, note="synthetic fixture")
    monkeypatch.setattr(S, "_frames", lambda source, times=None: [])
    prof, fresh = S.select_optics("clip.insv", SERIAL, "v1", True)
    # Onsets carry in the fitted profile; the bias is derived from
    # them, never served from a stored field or a code literal;
    # poison candidate keys (other than deflare/gain) still do not
    # cross over, and the candidate's own roll/yaw lose to the
    # fitted profile's.
    assert (prof["fov_a"], prof["fov_b"]) == (FIT_FA, FIT_FB)
    assert prof["fov_source"] == "stored-fitted"
    assert prof["rim_onset_a_deg"] == 91.2
    assert prof["rim_onset_b_deg"] == 97.0
    assert prof.get("seam_bias_deg") != 9.9
    assert S.derive_seam_bias(prof) == pytest.approx(2.9, abs=1e-9)
    assert prof["roll_b_deg"] == FIT_ROLL
    assert prof["yaw_b_deg"] == FIT_YAW
    for poison in ("narrow_joint", "score"):
        assert poison not in prof
    assert prof["superseded_optics"] == [stored_id]
    assert fresh is False


def test_fitted_profile_no_onsets_derives_zero(cfg, monkeypatch):
    R.record_measured(SERIAL, model="Insta360 X4", fw="v1")
    R.record_fitted_optics(SERIAL, {"fov_a": FIT_FA, "fov_b": FIT_FB,
                                    "fw": "v1", "status": "confirmed"})
    monkeypatch.setattr(S, "_frames", lambda source, times=None: [])
    prof, fresh = S.select_optics("clip.insv", SERIAL, "v1", True)
    assert (prof["fov_a"], prof["fov_b"]) == (FIT_FA, FIT_FB)
    assert "rim_onset_a_deg" not in prof
    assert S.derive_seam_bias(prof) == 0.0
    assert fresh is False


def test_cli_cert_records_seam_bias(cfg, monkeypatch, capsys):
    """Drive main() hermetically to the written certificate (pattern
    from test_fitted_fov_pair): fitted profile with measured onsets
    derives bias 2.9 in both the optics cert
    (with the onset inputs recorded) and the reframe stitch record."""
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
        SERIAL, {"fov_a": FIT_FA, "fov_b": FIT_FB, "fw": "v1",
                 "status": "confirmed", "roll_b_deg": FIT_ROLL,
                 "yaw_b_deg": FIT_YAW}, supersedes=[stored_id])
    fitted_id = fitted_entry["optics"][-1]["id"]
    R.record_rim_onsets(SERIAL, 91.2, 97.0, note="synthetic fixture")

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
    assert optics["lens_fov_a"] == FIT_FA
    assert optics["lens_fov_b"] == FIT_FB
    assert optics["roll_b_deg"] == FIT_ROLL
    assert optics["yaw_b_deg"] == FIT_YAW
    assert optics["seam_bias_deg"] == pytest.approx(2.9, abs=1e-9)
    assert optics["rim_onset_a_deg"] == 91.2
    assert optics["rim_onset_b_deg"] == 97.0
    assert cert["stitch"]["seam_bias_deg"] == pytest.approx(2.9, abs=1e-9)
    assert cert["stitch"]["yaw_b_deg"] == FIT_YAW


def test_probe_plateau_for_bias():
    # bias 0 keeps the historical window bit-identical.
    assert stitch_mod.probe_plateau_for_bias(185.6, 197.5, 0.0) == (10, 40)
    assert stitch_mod.probe_plateau_for_bias(
        185.6, 197.5, 0.0, onset_a=91.2, onset_b=97.0) == (10, 40)
    # Without onset data the FOV-edge rule stands (1.5 deg inside
    # the rising lens's fitted edge).
    assert stitch_mod.probe_plateau_for_bias(185.6, 197.5, 2.9) == (14, 24)
    # With onsets, the outer reach is also derived from the rising
    # lens's fringe onset: reach incidence 90+|bias|+outer*360/w must
    # stay strictly below that onset (0.5 deg guard before rounding
    # down). B onset binds here: (97.0-92.9-0.5)*2048/360 = 20.5 -> 20.
    p = stitch_mod.probe_plateau_for_bias(
        185.6, 197.5, 2.9, onset_a=91.2, onset_b=97.0)
    assert p == (14, 20)
    assert 90.0 + 2.9 + p[1] * 360.0 / 2048 < 97.0
    # Negative bias binds on A's onset instead (flipped fixture).
    pf = stitch_mod.probe_plateau_for_bias(
        197.5, 185.6, -2.9, onset_a=97.0, onset_b=91.2)
    assert pf == (14, 20)
    assert 90.0 + 2.9 + pf[1] * 360.0 / 2048 < 97.0
    # Bias at the coverage limit leaves no fringe-safe window, with
    # or without onset data.
    assert stitch_mod.probe_plateau_for_bias(185.6, 197.5, 6.75) is None
    assert stitch_mod.probe_plateau_for_bias(
        185.6, 197.5, 6.75, onset_a=91.2, onset_b=97.0) is None


def test_video_step_probe_plateau_forwarded():
    # video_step_probe works in width-2048 seam coords (production).
    ea = np.full((64, 2048, 3), 100, np.uint8)
    eb = np.full((64, 2048, 3), 110, np.uint8)
    wgt, _ = blend_weight(2048, 64, 4.0, 185.6, 197.5)
    steps, _, per_row = stitch_mod.video_step_probe(ea, eb, wgt, seams=(512,),
                                           plateau=(14, 24))
    # Left of the seam rides lens B (110), right rides lens A (100):
    # step = right - left = -10 DN.
    assert steps[512] == pytest.approx([-10.0, -10.0, -10.0], abs=1e-6)
    assert per_row[512] == pytest.approx([-10.0, -10.0, -10.0], abs=1e-6)


def test_record_rim_onsets_roundtrip_and_refusals(cfg):
    R.record_measured("SYNTHSERIAL1", model="Synthetic X", fw="v1")
    R.record_optics("SYNTHSERIAL1", _prof(185.6, 185.6),
                    serial_known=True)
    R.record_rim_onsets("SYNTHSERIAL1", 91.0, 96.5, note="fixture")
    prof = R.optics_for("SYNTHSERIAL1", "v1")[0]
    assert prof["rim_onset_a_deg"] == 91.0
    assert prof["rim_onset_b_deg"] == 96.5
    assert prof["rim_onset_note"] == "fixture"
    with pytest.raises(ValueError):
        R.record_rim_onsets("model:Synthetic X", 91.0, 96.5,
                            serial_known=False)


def test_derive_absurd_onsets_zero():
    # Incidence is an arccos range (0, 180]: onsets outside it are
    # not measurements and derive 0, never a clamped-to-coverage
    # bias read off garbage. A physical onset beyond the FOV edge
    # (no fringe in view) still clamps through the coverage window.
    assert derive_seam_bias_deg(185.6, 197.5, 91.2, 999.0) == 0.0
    assert derive_seam_bias_deg(185.6, 197.5, 91.2, 181.0) == 0.0
    assert derive_seam_bias_deg(185.6, 197.5, -5.0, 97.0) == 0.0
    assert derive_seam_bias_deg(185.6, 197.5, 0.0, 97.0) == 0.0
    assert derive_seam_bias_deg(185.6, 197.5, 91.2, 115.0) == \
        pytest.approx(6.5, abs=1e-9)


def test_fitted_entry_onsets_served_not_transplanted(monkeypatch):
    # Pinned behaviour (migrated semantics): the fitted registry
    # entry serves its OWN rim onsets; superseded profiles' onsets
    # are never transplanted into the serving (the pre-migration
    # fitted gate carried stored[0]'s onsets through a whitelist --
    # that rule died with the serial gate).
    profs = [{"id": "p0", **_prof(184.0, 186.5),
              "rim_onset_a_deg": 80.0, "rim_onset_b_deg": 80.0},
             {"id": "fit1", "fitted": True, **_prof(185.6, 197.5),
              "rim_onset_a_deg": 91.2, "rim_onset_b_deg": 97.0},
             {"id": "p1", **_prof(184.0, 186.5),
              "rim_onset_a_deg": 85.0, "rim_onset_b_deg": 85.0}]
    monkeypatch.setattr(S, "optics_for", lambda serial, fw: profs)
    prof, fresh = S.select_optics("clip.insv", SERIAL, "v1", True)
    assert prof["rim_onset_a_deg"] == 91.2
    assert prof["rim_onset_b_deg"] == 97.0
    assert S.derive_seam_bias(prof) == pytest.approx(2.9, abs=1e-9)
    assert prof["superseded_optics"] == ["p0", "p1"]
    assert prof["fov_source"] == "stored-fitted"
    assert fresh is False


def test_leveling_fallback_refuses_under_bias(tmp_path):
    # The multiband-meridian fallback measures/feathers at the
    # unbiased seams (512/1536, plateau (10, 40)): under a nonzero
    # bias that would paint the correction on the wrong seam, so
    # the fallback refuses loudly instead (the CLI cert records
    # leveling not applied). At bias 0 it delegates unchanged.
    with pytest.raises(ValueError, match="seam bias"):
        stitch_mod.leveling_fallback_steps(
            str(tmp_path / "nope.png"), seam_bias_deg=2.9)
    import cv2
    img = np.full((64, 2048, 3), 100, np.uint8)
    p = tmp_path / "still.png"
    cv2.imwrite(str(p), img)
    steps = stitch_mod.leveling_fallback_steps(str(p), seam_bias_deg=0.0)
    assert set(steps) == {512, 1536}


def test_tone_fit_seam_label():
    # The cert label names the seam the tone fit actually used:
    # blend_weight at the (possibly biased) meridian. No stale
    # hardcoded dose from an earlier draft.
    assert stitch_mod.tone_fit_seam_label(0.0) == \
        "both-meridians fit (d0)"
    lbl = stitch_mod.tone_fit_seam_label(2.9)
    assert "2.9" in lbl and "d3" not in lbl
    assert stitch_mod.tone_fit_seam_label(-1.5) != lbl


def test_tone_fields_cache_names_follow_bias(tmp_path, monkeypatch):
    # PNG filenames must carry the bias token whenever bias != 0:
    # gains.json keys already differ by bias, so without the token
    # a bias-B run overwrites bias-A's files and a later bias-A
    # cache hit hands back B's lobes (stale cross-reuse). The
    # unconditional _2seam token rides every name: tone content
    # changed at the second seam for every spec (it was identically
    # zero there), so default names could not stay bit-identical.
    # The unconditional _elevgain2 token likewise: the elevation
    # stage's B lobe is part of every fit's content (token versioned
    # for the output-clip/brightness-cap fit change).
    _isolate_cache(tmp_path, monkeypatch)
    rng = np.random.default_rng(0)
    ea = (rng.random((128, 256, 3)) * 255).astype(np.float32)
    eb = np.clip(ea + 10.0, 0, 255)
    monkeypatch.setattr(
        stitch_mod, "lens_equirects",
        lambda *a, **k: (ea.copy(), eb.copy()))
    src = tmp_path / "clip.insv"
    src.write_bytes(b"x" * 64)

    def run(bias):
        spec = StitchSpec(lens_fov_a=185.6, lens_fov_b=197.5,
                          seam_bias_deg=bias)
        outs, _info = stitch_mod.tone_fields(
            str(src), spec, (1.0, 1.0, 1.0), 0.0,
            sphere_size=(256, 128))
        return outs

    outs0 = run(0.0)
    assert {p.name for p in outs0} == {
        "tone_clip_t0_toneA_pos_2seam_elevgain2.png",
        "tone_clip_t0_toneA_neg_2seam_elevgain2.png",
        "tone_clip_t0_toneB_pos_2seam_elevgain2.png",
        "tone_clip_t0_toneB_neg_2seam_elevgain2.png"}
    outs1 = run(2.9)
    assert all("_seambias2.9" in p.name for p in outs1)
    assert {p.name for p in outs1} != {p.name for p in outs0}
    snap = {p.name: p.read_bytes() for p in outs1}
    outs2 = run(1.0)
    assert all("_seambias1" in p.name for p in outs2)
    # Bias-A cache hit again: same files, contents untouched by the
    # intervening bias-B run (no stale cross-reuse via gains.json).
    outs1b = run(2.9)
    assert [p.name for p in outs1b] == [p.name for p in outs1]
    assert {p.name: p.read_bytes() for p in outs1b} == snap
    # Pure naming helper agrees with the filenames written.
    assert stitch_mod._tone_field_name("clip", 0.0, "toneA", "pos",
                                       0.0) == \
        "tone_clip_t0_toneA_pos_2seam_elevgain2.png"
    assert stitch_mod._tone_field_name("clip", 0.0, "toneA", "pos",
                                       2.9) == \
        "tone_clip_t0_toneA_pos_seambias2.9_2seam_elevgain2.png"
