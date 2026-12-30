"""Shared serving preparation: rim trim + per-segment cert trim rects.

Pins:
1. rim radius pin: a lens contributes zero past its rim-cap degree at
   EITHER seam (A cap 90.91 deg at FOV 184, B cap 92.14 deg at 186.5,
   bin 92 upper edge under the equidistant mapping).
2. trim-rect application pin: inside a gated rect the weight is
   single-source (A), coverage-invalid pixels restore the other lens,
   and the weight outside the rects is the untouched routed weight.
3. cache-key sensitivity: rim bin and trim rects change the mask file
   (and its contents), names stay bounded.
4. segment plumbing: a >4 s window returns a mask track whose
   segments carry the mocked cert rects (skipped spans excluded), a
   <=4 s window returns one PNG, and an extraction failure degrades
   to the rim-trimmed base mask with a recorded failed status.
5. sphere_filtergraph takes the segment mask as override without
   changing the graph inputs.
6. start=None probes at bake-relative frame-0 times (0.5, 1.5, ...),
   never at a representative-frame offset; negative start refused.
7. probe cache: a second identical segment call re-invokes no probe.
8. decode-the-track: the ffv1 mask track switches rects exactly at
   the segment join frame (40 at 10 fps), rects differ per segment.
9. _merge_rects bbox-union pin; eroded-validity restore through the
   segment path; plain mask (rim off, no rects) bit-identical to the
   parent-tree blend_weight bytes; mask cache bound prunes oldest.
10. render()-level start pin: render() itself passes the effective
    snapped start to segment_trim_masks (None -> 0.0, sub-frame start
    -> snapped frame), not only segment_trim_masks tested direct.
11. probe-key pin: key changes with source mtime/size and with spec
    identity fields; an unstat-able source keys to None (no cache).
"""

import cv2
import numpy as np
import pytest

import steadycut.render.nearfield as nearfield
import steadycut.render.reframe as reframe
import steadycut.render.stitch as stitch
from steadycut.render.reframe import ControlPoint, mask_input_args, render
from steadycut.render.stitch import (StitchSpec, _merge_rects,
                                     apply_rim_trim,
                                     apply_serving_trim, mask_path,
                                     rim_cap_deg, segment_trim_masks,
                                     sphere_filtergraph)

FA, FB = 184.0, 186.5


def _incidence(w, h):
    ys, xs = np.mgrid[0:h, 0:w].astype(float)
    az = (xs / w) * 2 * np.pi
    el = (0.5 - ys / h) * np.pi
    dz = np.cos(el) * np.cos(az)
    return (np.arccos(np.clip(-dz, -1, 1)),
            np.arccos(np.clip(dz, -1, 1)))


def test_rim_cap_degrees():
    assert rim_cap_deg(FA, 92) == pytest.approx(90.91, abs=0.01)
    assert rim_cap_deg(FB, 92) == pytest.approx(92.14, abs=0.01)
    # per-bin step is (1.02/96) of the half-FOV
    assert rim_cap_deg(FA, 0) == pytest.approx(1.02 / 96 * FA / 2)


def test_rim_trim_zero_contribution_past_cap_both_seams():
    w, h = 512, 256
    base = np.full((h, w), 0.5)
    out = apply_rim_trim(base, FA, FB, 92)
    inc_a, inc_b = _incidence(w, h)
    cap_a, cap_b = np.radians(rim_cap_deg(FA, 92)), np.radians(
        rim_cap_deg(FB, 92))
    # past A cap but inside B cap: A contributes zero (w=1 shows B)
    only_b = (inc_a > cap_a) & (inc_b <= cap_b)
    only_a = (inc_b > cap_b) & (inc_a <= cap_a)
    assert only_b.any() and only_a.any()
    assert np.all(out[only_b] == 1.0)
    assert np.all(out[only_a] == 0.0)
    # seam cores (both inside caps) keep the blend weight
    both = (inc_a <= cap_a) & (inc_b <= cap_b)
    assert np.all(out[both] == 0.5)
    # no pixel is outside both caps (no hole)
    assert not ((inc_a > cap_a) & (inc_b > cap_b)).any()


def test_serving_trim_rect_semantics():
    w, h = 128, 64
    base = np.full((h, w), 0.7)
    valid_a = np.ones((h, w), bool)
    valid_b = np.ones((h, w), bool)
    valid_a[20:30, 60:70] = False
    valid_b[20:30, 90:100] = False
    out = apply_serving_trim(base, [(15, 35, 40, 110)], valid_a, valid_b)
    # gated rect core: A sole-source where A valid
    assert np.all(out[18:32, 45:55] == 0.0)
    # A invalid inside rect: B restored
    assert np.all(out[22:28, 62:68] == 1.0)
    # B invalid inside rect: A shown (already A side post-trim)
    assert np.all(out[22:28, 92:98] == 0.0)
    # outside the rects (past the feather) the weight is untouched
    assert np.all(out[:10, :] == 0.7)
    assert np.all(out[50:, :] == 0.7)
    assert np.all(out[:, :20] == 0.7)


def test_mask_cache_key_sensitivity(tmp_path, monkeypatch):
    monkeypatch.setattr(stitch, "cache_dir", lambda: tmp_path)
    plain = mask_path(FA, 4.0, 256, 128, FB, rim_trim_bin=None)
    rim92 = mask_path(FA, 4.0, 256, 128, FB, rim_trim_bin=92)
    rim80 = mask_path(FA, 4.0, 256, 128, FB, rim_trim_bin=80)
    rect = mask_path(FA, 4.0, 256, 128, FB, rim_trim_bin=92,
                     trim_rects=[(10, 60, 180, 210)])
    names = {plain.name, rim92.name, rim80.name, rect.name}
    assert len(names) == 4
    for name in names:
        assert len(name.encode()) <= 255
    imgs = {k: cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            for k, p in (("plain", plain), ("rim92", rim92),
                         ("rim80", rim80), ("rect", rect))}
    assert not np.array_equal(imgs["plain"], imgs["rim92"])
    assert not np.array_equal(imgs["rim92"], imgs["rim80"])
    assert not np.array_equal(imgs["rim92"], imgs["rect"])
    # rim92 still reaches both lens centres (255 B at x=0, 0 A at x=w/2)
    assert imgs["rim92"][64, 0] == 255
    assert imgs["rim92"][64, 128] == 0


def _fake_eq_pair(h=128, w=256, seed=3):
    rng = np.random.default_rng(seed)
    return ((rng.random((h, w, 3)) * 255).astype(np.uint8),
            (rng.random((h, w, 3)) * 255).astype(np.uint8))


def _fake_cert(rect=(10, 60, 100, 130)):
    return {"spans": [
        {"rect": list(rect), "action": "warp+trim+patch", "dx": 38},
        {"rect": [20, 40, 30, 60], "action": "skip-dx-exceeds-parallax",
         "dx": 200}]}


def _segment_setup(tmp_path, monkeypatch, fail=False):
    monkeypatch.setattr(stitch, "cache_dir", lambda: tmp_path)
    stitch._PROBE_CACHE.clear()

    def fake_equirects(source, spec, gain, t, tmp, sphere_size=(2048, 1024)):
        if fail:
            raise RuntimeError("extract boom")
        return _fake_eq_pair(sphere_size[1], sphere_size[0])

    monkeypatch.setattr(stitch, "lens_equirects", fake_equirects)
    monkeypatch.setattr(
        nearfield, "auto_repair",
        lambda ea, eb, wgt, fa, fb: (ea, _fake_cert()))
    return StitchSpec(lens_fov_a=FA, lens_fov_b=FB, seam="meridian")


def test_segment_masks_single_window_is_png(tmp_path, monkeypatch):
    spec = _segment_setup(tmp_path, monkeypatch)
    mask, info = segment_trim_masks("fake.insv", spec, (1.0, 1.0, 1.0),
                                    10.0, 4.0, "10",
                                    sphere_size=(256, 128))
    assert mask.suffix == ".png"
    assert info["applied"] and len(info["segments"]) == 1
    seg = info["segments"][0]
    assert seg["status"] == "ok" and seg["rim_trim_bin"] == 92
    assert seg["rects"] == [[10, 60, 100, 130]]  # skipped span excluded


def test_segment_masks_long_window_is_track(tmp_path, monkeypatch):
    spec = _segment_setup(tmp_path, monkeypatch)
    mask, info = segment_trim_masks("fake.insv", spec, (1.0, 1.0, 1.0),
                                    10.0, 6.0, "10",
                                    sphere_size=(256, 128))
    assert mask.suffix == ".mkv" and mask.exists()
    assert len(info["segments"]) == 2
    assert info["mask_frames"][0] == 40  # 4 s at 10 fps
    assert info["mask_frames"][1] > 20   # remainder + slack
    for seg in info["segments"]:
        assert seg["rects"] == [[10, 60, 100, 130]]


def test_segment_masks_failure_falls_back_loudly(tmp_path, monkeypatch,
                                                 capsys):
    spec = _segment_setup(tmp_path, monkeypatch, fail=True)
    mask, info = segment_trim_masks("fake.insv", spec, (1.0, 1.0, 1.0),
                                    10.0, 4.0, "10",
                                    sphere_size=(256, 128))
    assert mask.suffix == ".png" and mask.exists()
    seg = info["segments"][0]
    assert seg["status"].startswith("failed:")
    assert seg["rects"] == []
    assert "WARNING" in capsys.readouterr().out


def test_mask_input_args_track_has_no_loop():
    # regression: -loop is image2-only; on the ffv1 mask track ffmpeg
    # refuses the whole render ("Option loop not found", 17 s smoke)
    assert mask_input_args("mask.png", "30000/1001") == [
        "-loop", "1", "-framerate", "30000/1001", "-i", "mask.png"]
    assert mask_input_args("maskseg.mkv", "30000/1001") == ["-i", "maskseg.mkv"]


def test_sphere_filtergraph_mask_override(tmp_path, monkeypatch):
    monkeypatch.setattr(stitch, "cache_dir", lambda: tmp_path)
    spec = StitchSpec(lens_fov_a=FA, lens_fov_b=FB)
    override = tmp_path / "segmask.mkv"
    override.write_bytes(b"")
    fg, mask = sphere_filtergraph(spec, (1.0, 1.0, 1.0), (256, 128),
                                  mask_override=override)
    assert mask == override
    assert "maskedmerge" in fg and "[2:v]" in fg
    # default path still builds the rim-trimmed mask
    _, default_mask = sphere_filtergraph(spec, (1.0, 1.0, 1.0), (256, 128))
    assert "_rim92" in default_mask.name


def test_merge_rects_bbox_union():
    # overlapping (within the 12 px feather reach) merge to bbox
    assert _merge_rects([(10, 50, 100, 130), (40, 80, 120, 160)]) == [
        (10, 80, 100, 160)]
    # gap of exactly 12 merges; 13 does not
    assert _merge_rects([(0, 10, 0, 10), (22, 30, 0, 10)]) == [(0, 30, 0, 10)]
    assert _merge_rects([(0, 10, 0, 10), (23, 30, 0, 10)]) == [
        (0, 10, 0, 10), (23, 30, 0, 10)]
    # disjoint rects stand, input order does not matter
    assert _merge_rects([(50, 60, 50, 60), (0, 10, 0, 10)]) == [
        (0, 10, 0, 10), (50, 60, 50, 60)]
    assert _merge_rects([]) == []


def test_segment_start_none_probes_at_frame_zero(tmp_path, monkeypatch):
    # A bake with start=None applies no -ss and begins at frame 0, so
    # probes/edges are bake-relative to 0.0 (fail-old: 5.5, 6.5, ...
    # from the representative-frame 5.0 assumption).
    spec = _segment_setup(tmp_path, monkeypatch)
    times = []
    orig = stitch.lens_equirects

    def recording(source, spec_, gain, t, tmp, sphere_size=(2048, 1024)):
        times.append(t)
        return orig(source, spec_, gain, t, tmp, sphere_size=sphere_size)

    monkeypatch.setattr(stitch, "lens_equirects", recording)
    mask, info = segment_trim_masks("fake.insv", spec, (1.0, 1.0, 1.0),
                                    None, 4.0, "10",
                                    sphere_size=(256, 128))
    assert times == [0.5, 1.5, 2.5, 3.5]
    assert info["start"] == 0.0
    seg = info["segments"][0]
    assert (seg["t0"], seg["t1"]) == (0.0, 4.0)


def test_segment_negative_start_refused(tmp_path, monkeypatch):
    spec = _segment_setup(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="snapped bake start"):
        segment_trim_masks("fake.insv", spec, (1.0, 1.0, 1.0),
                           -1.0, 4.0, "10", sphere_size=(256, 128))


def test_probe_cache_second_call_does_not_reprobe(tmp_path, monkeypatch):
    spec = _segment_setup(tmp_path, monkeypatch)
    # A real source file: an unstat-able source is (safe by design)
    # not cached, so the reuse pin needs a stat-able path.
    source = tmp_path / "src.insv"
    source.write_bytes(b"fake-source")
    calls = []
    orig = stitch.lens_equirects

    def counting(source_, spec_, gain, t, tmp, sphere_size=(2048, 1024)):
        calls.append(t)
        return orig(source_, spec_, gain, t, tmp, sphere_size=sphere_size)

    monkeypatch.setattr(stitch, "lens_equirects", counting)
    mask1, info1 = segment_trim_masks(str(source), spec, (1.0, 1.0, 1.0),
                                      10.0, 4.0, "10",
                                      sphere_size=(256, 128))
    assert calls == [10.5, 11.5, 12.5, 13.5]
    assert info1["probe_cache"]["misses"] == 4
    mask2, info2 = segment_trim_masks(str(source), spec, (1.0, 1.0, 1.0),
                                      10.0, 4.0, "10",
                                      sphere_size=(256, 128))
    assert calls == [10.5, 11.5, 12.5, 13.5]  # no new probes
    assert mask2.name == mask1.name
    assert info2["probe_cache"]["hits"] == 4
    assert info2["probe_cache"]["misses"] == 0
    assert all(p.get("cached") for p in info2["segments"][0]["probes"])
    assert info2["segments"][0]["rects"] == [[10, 60, 100, 130]]
    # Source changed under the same path (mtime bump): cached probes
    # for a replaced file must not serve -- every probe re-runs.
    st = source.stat()
    import os
    os.utime(source, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))
    mask3, info3 = segment_trim_masks(str(source), spec, (1.0, 1.0, 1.0),
                                      10.0, 4.0, "10",
                                      sphere_size=(256, 128))
    assert calls == [10.5, 11.5, 12.5, 13.5] * 2  # reprobed, not served
    assert info3["probe_cache"]["hits"] == 0
    assert info3["probe_cache"]["misses"] == 4
    assert mask3.name == mask1.name


def test_decode_mask_track_switches_at_segment_join(tmp_path, monkeypatch):
    # Per-segment rects differ; decode the ffv1 track and pin the
    # switch to the join frame (frame 40 = 4 s at 10 fps). FOV 200
    # puts a B-visible (base weight 1) yet A-valid strip beside the
    # seam so the trim is visible in the decoded pixels.
    monkeypatch.setattr(stitch, "cache_dir", lambda: tmp_path)
    stitch._PROBE_CACHE.clear()
    rect_a, rect_b = (190, 260, 760, 815), (270, 340, 760, 815)
    state = {}

    def fake_equirects(source, spec, gain, t, tmp, sphere_size=(2048, 1024)):
        state["t"] = t
        return _fake_eq_pair(sphere_size[1], sphere_size[0])

    def fake_cert(ea, eb, wgt, fa, fb):
        rect = rect_a if state["t"] < 14 else rect_b
        return ea, {"spans": [{"rect": list(rect),
                               "action": "warp+trim+patch", "dx": 5}]}

    monkeypatch.setattr(stitch, "lens_equirects", fake_equirects)
    monkeypatch.setattr(nearfield, "auto_repair", fake_cert)
    spec = StitchSpec(lens_fov_a=200.0, lens_fov_b=200.0, seam="meridian")
    mask, info = segment_trim_masks("fake.insv", spec, (1.0, 1.0, 1.0),
                                    10.0, 6.0, "10",
                                    sphere_size=(1024, 512))
    assert mask.suffix == ".mkv"
    assert info["segments"][0]["rects"] == [list(rect_a)]
    assert info["segments"][1]["rects"] == [list(rect_b)]
    cap = cv2.VideoCapture(str(mask))
    frames = {}
    for idx in (38, 39, 40, 41):
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        assert ok, idx
        frames[idx] = frame
    cap.release()
    # switch exactly at the join: stable within each segment
    assert np.array_equal(frames[38], frames[39])
    assert np.array_equal(frames[40], frames[41])
    assert not np.array_equal(frames[39], frames[40])
    # seg-A rect core (upper): trimmed (0) in seg A, B-visible in seg B.
    # Core sits inside the both-valid strip beside the seam (x 778-790
    # at FOV 200), where base weight is saturated B and A is valid.
    assert frames[39][210:240, 778:790].mean() < 10
    assert frames[40][210:240, 778:790].mean() > 245
    # seg-B rect core (lower): B-visible in seg A, trimmed in seg B
    assert frames[39][290:320, 778:790].mean() > 245
    assert frames[40][290:320, 778:790].mean() < 10
    # difference confined to the feather-expanded union of the rects
    diff = np.any(frames[39] != frames[40], axis=2)
    allowed = np.zeros(diff.shape, bool)
    for (y0, y1, x0, x1) in (rect_a, rect_b):
        allowed[max(0, y0 - 12):y1 + 13, max(0, x0 - 12):x1 + 13] = True
    assert not (diff & ~allowed).any()


def test_segment_eroded_validity_restores_in_rect(tmp_path, monkeypatch):
    # Real eroded_validity through the segment path: A is black (hence
    # coverage-invalid) in a block inside the trim rect, so B is
    # restored there (255) while valid-A rect pixels trim to A (0).
    monkeypatch.setattr(stitch, "cache_dir", lambda: tmp_path)
    stitch._PROBE_CACHE.clear()
    eq_a = np.full((128, 256, 3), 160, np.uint8)
    eq_a[50:80, 180:195] = 0
    eq_b = np.full((128, 256, 3), 160, np.uint8)
    monkeypatch.setattr(
        stitch, "lens_equirects",
        lambda source, spec, gain, t, tmp, sphere_size=(2048, 1024):
            (eq_a.copy(), eq_b.copy()))
    monkeypatch.setattr(
        nearfield, "auto_repair",
        lambda ea, eb, wgt, fa, fb: (ea, {"spans": [
            {"rect": [40, 90, 170, 210], "action": "trim-only",
             "dx": 0}]}))
    # FOV 200 puts both sample pixels inside both lenses' model
    # validity, so the eroded-validity restore (not the model) decides.
    spec = StitchSpec(lens_fov_a=200.0, lens_fov_b=200.0, seam="meridian")
    mask, info = segment_trim_masks("fake.insv", spec, (1.0, 1.0, 1.0),
                                    10.0, 4.0, "10",
                                    sphere_size=(256, 128))
    img = cv2.imread(str(mask), cv2.IMREAD_GRAYSCALE)
    assert img[65, 190] == 255   # A-invalid block core: B restored
    assert img[45, 192] == 0     # A-valid rect pixel: trimmed to A


def test_plain_mask_bit_identical_to_parent_formula(tmp_path, monkeypatch):
    # rim off + no rects must reproduce the parent-tree mask bytes:
    # blend_weight * 255 under the unprefixed parent filename.
    monkeypatch.setattr(stitch, "cache_dir", lambda: tmp_path)
    from steadycut.render.sphere_maps import blend_weight
    plain = mask_path(FA, 4.0, 256, 128, FB, rim_trim_bin=None,
                      trim_rects=())
    assert "_rim" not in plain.name and "_trim" not in plain.name
    expected, _ = blend_weight(256, 128, 4.0, FA, FB)
    img = cv2.imread(str(plain), cv2.IMREAD_GRAYSCALE)
    assert np.array_equal(img, (expected * 255).astype(np.uint8))


def test_mask_cache_bound_prunes_oldest(tmp_path, monkeypatch):
    monkeypatch.setattr(stitch, "cache_dir", lambda: tmp_path)
    monkeypatch.setattr(stitch, "MASK_CACHE_MAX_FILES", 3)
    paths = [mask_path(FA, 4.0, 256, 128, FB, rim_trim_bin=b)
             for b in (90, 91, 92, 93, 94)]
    kept = list(tmp_path.glob("mask_*.png"))
    assert len(kept) <= 3
    assert paths[-1].exists()  # newest survives


def test_probe_cache_key_pins_mtime_size_and_spec_identity(tmp_path):
    # Unit pin for _probe_cache_key: a replaced file at the same path
    # (different mtime and/or size) must not serve a replaced file's probes, and every
    # spec identity field that changes the probe
    # must change the key. An unstat-able source keys to None, which
    # _probe_cache_get/_put treat as no-cache.
    import os
    from dataclasses import replace

    source = tmp_path / "src.insv"
    source.write_bytes(b"1234")
    spec = StitchSpec(lens_fov_a=FA, lens_fov_b=FB, seam="meridian")
    key = stitch._probe_cache_key
    base = key(str(source), spec, (1.0, 1.0, 1.0), 10.5, (256, 128), 92)
    assert base is not None
    assert base == key(str(source), spec, (1.0, 1.0, 1.0), 10.5,
                       (256, 128), 92)
    # mtime-only change (same size/content length)
    st = source.stat()
    os.utime(source, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))
    key_mtime = key(str(source), spec, (1.0, 1.0, 1.0), 10.5,
                    (256, 128), 92)
    assert key_mtime != base
    # size change
    source.write_bytes(b"12345")
    key_size = key(str(source), spec, (1.0, 1.0, 1.0), 10.5,
                   (256, 128), 92)
    assert key_size != key_mtime and key_size != base
    # spec identity fields
    assert key(str(source), replace(spec, lens_fov_a=FA + 1),
               (1.0, 1.0, 1.0), 10.5, (256, 128), 92) != key_size
    assert key(str(source), replace(spec, lens_fov_b=FB + 1),
               (1.0, 1.0, 1.0), 10.5, (256, 128), 92) != key_size
    assert key(str(source), replace(spec, trim_certs=False),
               (1.0, 1.0, 1.0), 10.5, (256, 128), 92) != key_size
    assert key(str(source), replace(spec, ramp_deg=5.0),
               (1.0, 1.0, 1.0), 10.5, (256, 128), 92) != key_size
    assert key(str(source), spec, (1.0, 1.0, 1.0), 10.5,
               (256, 128), 80) != key_size  # rim bin
    assert key(str(source), spec, (1.0, 1.0, 2.0), 10.5,
               (256, 128), 92) != key_size  # gain
    assert key(str(source), spec, (1.0, 1.0, 1.0), 11.5,
               (256, 128), 92) != key_size  # probe t
    # stat failure -> no-cache sentinel, and get/put honour it
    missing = key(str(tmp_path / "missing.insv"), spec, (1.0, 1.0, 1.0),
                  10.5, (256, 128), 92)
    assert missing is None
    stitch._PROBE_CACHE.clear()
    assert stitch._probe_cache_get(None, (128, 256)) is None
    stitch._probe_cache_put(None, [(1, 2, 3, 4)], [], None)
    assert stitch._PROBE_CACHE == {}


def test_render_passes_effective_start_to_segment_trim(tmp_path, monkeypatch):
    # render()-level pin (not segment_trim_masks direct): render()
    # itself must hand segment_trim_masks the effective snapped bake
    # start -- 0.0 for start=None (frame 0, never a rep-frame guess),
    # and the snapped frame for a sub-frame non-None start. At the
    # pinned 10 fps grid, 10.19 snaps to 10.1.
    monkeypatch.setattr(reframe, "source_fps", lambda source: 10.0)
    source = tmp_path / "src.insv"
    source.write_bytes(b"fake-source")
    captured = []

    def fake_segment(src, spec, gain, start, duration, fps, sphere_size):
        captured.append(start)
        return (tmp_path / "mask.png", {"applied": True, "start": start})

    monkeypatch.setattr(stitch, "segment_trim_masks", fake_segment)
    monkeypatch.setattr(stitch, "tone_fields",
                        lambda *a, **k: (None, None))
    monkeypatch.setattr(
        stitch, "sphere_filtergraph",
        lambda spec, gain, sphere_size=(256, 128), tone=None,
        mask_override=None: ("[c][d][e]maskedmerge[s]", mask_override))
    monkeypatch.setattr(stitch, "bake_lens_tracks",
                        lambda *a, **k: (tmp_path / "a.mp4",
                                          tmp_path / "b.mp4"))
    runs = []
    monkeypatch.setattr(reframe.subprocess, "run",
                        lambda args, **k: runs.append(args))
    spec = StitchSpec(lens_fov_a=FA, lens_fov_b=FB, seam="meridian",
                      gain=(1.0, 1.0, 1.0))
    path = [ControlPoint(t=0.0, fov=100.0)]
    render(str(source), str(tmp_path / "out.mp4"), path,
           duration=4.0, start=None, stitch=spec, sphere_size=(256, 128))
    assert captured == [0.0]
    assert getattr(render, "stitch_record")["serving_prep"]["start"] == 0.0
    render(str(source), str(tmp_path / "out.mp4"), path,
           duration=4.0, start=10.19, stitch=spec, sphere_size=(256, 128))
    assert captured == [0.0, pytest.approx(10.1)]
    assert captured[1] != 10.19  # snapped, not the raw request
    assert len(runs) == 2  # ffmpeg fully stubbed, render completed

