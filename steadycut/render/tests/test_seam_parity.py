"""Video/stills seam parity for the rim-blue fold in the bake.

The stills path applies rim_blue_correct per lens; the video bake
subtracts a looped deflare carrier. S1 folds the measured rim field
into that carrier (no graph change). Legs:

1. field identity: folded carrier B == deflare + rim_blue_correct's
   subtraction on the same frame (within quantization); a flat field
   folds to zero (no dark ring where no ring was measured).
2. cache key: different rim profiles -> different carrier files;
   the folded key differs from the pre-fold deflare key.
3. score: synthetic ringed lens pair through the real serving bake
   graph (ffmpeg subprocess, carrier size shrunk to the synthetic
   frame size) vs the stills rim stage on the same frames; seam
   band B-R excess in video within TOL of stills. Plus a captured-graph
   leg (test_seek_precision monkeypatch pattern) asserting the bake
   loops the rim-hashed carriers at the existing deflare subtract
   points with no new inputs. The sphere-merge comparison lives in
   the env-gated real-footage leg (S0 measured both merges at
   <=5 DN B-R excess on rim-corrected equirects), so this file's
   stills reference is rim_blue_correct itself -- stated, not
   silently dropped.

TOL = 5 DN: the S0 stills band20/peak excess range on real footage
was 0..5 DN, so video within 5 DN of stills (either side) is at
stills level. All legs fail on the pre-fold tree because the folded
carriers do not exist there; the score leg's stills reference needs
the fold, so its parent-tree failure is setup, not discrimination.
"""
import shutil
import subprocess

import numpy as np
import pytest

import steadycut.render.stitch as stitch
from steadycut.render.rim import rim_blue_correct, rim_profile

TOL = 5.0  # DN, S0 stills excess range 0..5 (see module docstring)


def _ringed(h=256, w=256, ring=40.0, seed=4):
    rng = np.random.default_rng(seed)
    base = np.full((h, w, 3), 170, np.uint8).astype(float)
    base += rng.normal(0, 2, base.shape)
    ys, xs = np.mgrid[0:h, 0:w]
    r = np.sqrt((xs - w / 2) ** 2 + (ys - h / 2) ** 2) / (w / 2)
    base[:, :, 0] += np.clip((r - 0.85) / 0.15, 0, 1) * ring
    return np.clip(base, 0, 255).astype(np.uint8), r


def _band_excess(img, r):
    exc = img[:, :, 0].astype(float) - img[:, :, 2].astype(float)
    rim = np.median(exc[r >= 0.9])
    base = np.median(exc[(r > 0.45) & (r < 0.7)])
    return float(rim - base)


# --- Field identity -------------------------------------------

def test_fold_matches_rim_blue_correct_subtraction():
    img, _ = _ringed()
    corrected = rim_blue_correct(img).astype(float)
    stills_sub = img[:, :, 0].astype(float) - corrected[:, :, 0]
    centers, prof = rim_profile(img)
    corr = stitch.rim_subtract_corr(centers, prof)
    field = stitch.rim_field(img.shape, centers, corr)
    # rim_blue_correct round-trips through uint8; allow 1 DN.
    assert np.abs(field - stills_sub).max() <= 1.0
    # The folded carrier carries deflare + that same field.
    deflare = np.full(img.shape[:2], 7.0)
    plane, n_clipped = stitch.fold_deflare_rim(deflare, field)
    assert n_clipped == 0
    assert np.abs(plane.astype(float) - (deflare + stills_sub)).max() <= 1.0


def test_fold_flat_field_stays_zero():
    flat = np.full((128, 128, 3), 170, np.uint8)
    centers, prof = rim_profile(flat)
    corr = stitch.median_rim_corr(centers, [prof])
    assert float(corr.max()) == 0.0
    field = stitch.rim_field(flat.shape, centers, corr)
    assert float(field.max()) == 0.0


def test_median_rim_corr_rejects_outlier_sample():
    centers, _ = rim_profile(_ringed()[0])
    profs = []
    for peak in (40.0, 40.0, 100.0):
        p = np.zeros(len(centers))
        p[-6:] = peak
        profs.append(p)
    corr = stitch.median_rim_corr(centers, profs)
    assert 30.0 < float(corr.max()) < 55.0


# --- Saturation guard -------------------------------------------------

def test_fold_saturation_clips_and_counts_no_wrap():
    plane, n_clipped = stitch.fold_deflare_rim(
        np.full((8, 8), 200.0), np.full((8, 8), 100.0))
    assert n_clipped == 64
    assert int(plane.min()) >= stitch.RIM_FOLD_MAX
    assert int(plane.max()) == stitch.RIM_FOLD_MAX


def test_deflare_rim_frame_reports_saturation(tmp_path, monkeypatch):
    monkeypatch.setattr(stitch, "cache_dir", lambda: tmp_path)
    centers, _ = rim_profile(_ringed(64, 64)[0])
    huge = np.full(len(centers), 300.0)
    path, info = stitch.deflare_rim_frame(
        stitch.LENS_FOV_A, stitch.DEFLARE_POLY, 1.0, huge, centers,
        size=64, center=32.0)
    assert info["clipped"] > 0
    cv2 = __import__("cv2")
    plane = cv2.imread(str(path))[:, :, 0]
    assert int(plane.max()) == stitch.RIM_FOLD_MAX


def test_deflare_rim_frame_cache_hit_reports_same_clipped(
        tmp_path, monkeypatch):
    monkeypatch.setattr(stitch, "cache_dir", lambda: tmp_path)
    centers, _ = rim_profile(_ringed(64, 64)[0])
    huge = np.full(len(centers), 300.0)
    path1, info1 = stitch.deflare_rim_frame(
        stitch.LENS_FOV_A, stitch.DEFLARE_POLY, 1.0, huge, centers,
        size=64, center=32.0)
    path2, info2 = stitch.deflare_rim_frame(
        stitch.LENS_FOV_A, stitch.DEFLARE_POLY, 1.0, huge, centers,
        size=64, center=32.0)
    assert path1 == path2
    assert info1["clipped"] > 0
    assert info2.get("cached") is True
    assert info2["clipped"] == info1["clipped"]


# --- Cache key --------------------------------------------------

def test_rim_fold_cache_key_separates_profiles(tmp_path, monkeypatch):
    monkeypatch.setattr(stitch, "cache_dir", lambda: tmp_path)
    centers, _ = rim_profile(_ringed(128, 128)[0])
    plain = stitch.deflare_frame(stitch.LENS_FOV_A,
                                 stitch.DEFLARE_POLY, 1.0,
                                 size=128, center=64.0)
    corr_a = np.zeros(len(centers)); corr_a[-5:] = 40.0
    corr_b = np.zeros(len(centers)); corr_b[-5:] = 12.0
    pa, _ = stitch.deflare_rim_frame(stitch.LENS_FOV_A,
                                     stitch.DEFLARE_POLY, 1.0, corr_a,
                                     centers, size=128, center=64.0)
    pb, _ = stitch.deflare_rim_frame(stitch.LENS_FOV_A,
                                     stitch.DEFLARE_POLY, 1.0, corr_b,
                                     centers, size=128, center=64.0)
    assert plain.exists() and pa.exists() and pb.exists()
    assert len({plain.name, pa.name, pb.name}) == 3
    assert "_rim" not in plain.name
    assert "_rim" in pa.name and "_rim" in pb.name


# --- Measurement hook --------------------------------------------------

def test_measure_rim_corr_median_over_window(tmp_path, monkeypatch):
    monkeypatch.setattr(stitch, "cache_dir", lambda: tmp_path)
    cv2 = __import__("cv2")
    frame, _ = _ringed()
    writes = []

    def fake_run(cmd, **kwargs):
        out = cmd.split()[-1]
        writes.append(out)
        cv2.imwrite(out, frame)

    monkeypatch.setattr(stitch.subprocess, "run", fake_run)
    spec = stitch.StitchSpec(method="blend", deflare_scale=(1.0, 1.0))
    centers, corr_a, corr_b, info = stitch.measure_rim_corr(
        "src.insv", spec, (1.0, 1.0, 1.0), (1.0, 1.0),
        start=10.0, duration=10.0)
    assert info["n"] == [5, 5]
    assert info["times"][0] == 10.0
    assert len(centers) == 96
    assert float(corr_a.max()) > 20.0
    assert float(corr_b.max()) > 20.0
    assert len(writes) == 10  # 5 instants x 2 lenses


def test_measure_rim_corr_warns_on_partial_extracts(
        tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(stitch, "cache_dir", lambda: tmp_path)
    cv2 = __import__("cv2")
    frame, _ = _ringed()
    calls = {"n": 0}

    def fake_run(cmd, **kwargs):
        calls["n"] += 1
        if calls["n"] <= 4:  # first two instants, both lenses
            raise subprocess.CalledProcessError(1, cmd)
        cv2.imwrite(cmd.split()[-1], frame)

    monkeypatch.setattr(stitch.subprocess, "run", fake_run)
    spec = stitch.StitchSpec(method="blend", deflare_scale=(1.0, 1.0))
    _c, _ca, _cb, info = stitch.measure_rim_corr(
        "src.insv", spec, (1.0, 1.0, 1.0), (1.0, 1.0),
        start=10.0, duration=10.0)
    assert info["n"] == [3, 3]  # bake proceeds on partial extracts
    out = capsys.readouterr().out
    assert "CLI| WARNING rim measure lens A: usable frames 3/5" in out
    assert "CLI| WARNING rim measure lens B: usable frames 3/5" in out


# --- Captured graph carries folded carriers, no new inputs ----

def test_bake_graph_loops_rim_carriers_at_deflare_points(
        tmp_path, monkeypatch):
    cache = tmp_path / "cache"; cache.mkdir()
    monkeypatch.setattr(stitch, "cache_dir", lambda: cache)
    real = stitch.deflare_rim_frame

    def small(fov, poly, scale, corr, centers, **kw):
        return real(fov, poly, scale, corr, centers,
                    size=128, center=64.0)

    monkeypatch.setattr(stitch, "deflare_rim_frame", small)
    seen = {}

    def fake_run(args, **kwargs):
        if isinstance(args, str):  # rim-measure frame extract
            cv2 = __import__("cv2")
            cv2.imwrite(args.split()[-1],
                        np.full((128, 128, 3), 170, np.uint8))
            return
        seen["args"] = args

    monkeypatch.setattr(stitch.subprocess, "run", fake_run)
    spec = stitch.StitchSpec(method="blend", deflare_scale=(1.0, 1.0))
    stitch.bake_lens_tracks("src.insv", spec, stitch.GAIN_DEFAULT,
                            0.0, 1.0, tmp_path)
    args = seen["args"]
    assert args.count("-loop") == 2  # carriers only; no new inputs
    rim_inputs = [a for a in args if "_rim" in str(a)
                  and str(a).endswith(".png")]
    assert rim_inputs and all(a.endswith(".png") for a in rim_inputs)
    graph = args[args.index("-filter_complex") + 1]
    assert "[df1]blend=all_mode=subtract" in graph
    assert "[df2]blend=all_mode=subtract" in graph


# --- Real bake graph score vs stills rim stage ----------------

def _make_dual_stream(tmp_path, frame_a, frame_b):
    cv2 = __import__("cv2")
    pa, pb = tmp_path / "A.png", tmp_path / "B.png"
    cv2.imwrite(str(pa), frame_a)
    cv2.imwrite(str(pb), frame_b)
    src = tmp_path / "synth.mp4"
    subprocess.run(
        f"ffmpeg -hide_banner -v error -y "
        f"-loop 1 -framerate 10 -i {pa} -loop 1 -framerate 10 -i {pb} "
        f"-map 0:v -map 1:v -c:v libx264 -preset ultrafast -crf 10 "
        f"-pix_fmt yuv444p -t 0.5 {src}",
        shell=True, check=True)
    return src


def _first_frame(mp4, tmp_path, tag):
    out = tmp_path / f"{tag}.png"
    subprocess.run(
        f"ffmpeg -hide_banner -v error -i {mp4} -frames:v 1 -y {out}",
        shell=True, check=True)
    cv2 = __import__("cv2")
    return cv2.imread(str(out))


def test_measure_rim_corr_extracts_source_path_with_spaces(
        tmp_path, monkeypatch):
    monkeypatch.setattr(stitch, "cache_dir", lambda: tmp_path)
    fa, _ = _ringed(seed=4)
    fb, _ = _ringed(seed=9)
    src = _make_dual_stream(tmp_path, fa, fb)
    spaced = tmp_path / "dir with spaces" / "my clip.mp4"
    spaced.parent.mkdir()
    shutil.copy(src, spaced)
    spec = stitch.StitchSpec(method="blend", deflare_scale=(1.0, 1.0))
    _c, _ca, _cb, info = stitch.measure_rim_corr(
        str(spaced), spec, (1.0, 1.0, 1.0), (1.0, 1.0),
        start=0.0, duration=0.5)
    assert info["n"] == [5, 5]


def test_bake_fails_when_no_rim_frame_extractable(
        tmp_path, monkeypatch, capsys):
    cache = tmp_path / "cache"; cache.mkdir()
    monkeypatch.setattr(stitch, "cache_dir", lambda: cache)
    calls = []

    def fake_run(args, **kwargs):
        calls.append(args)
        if isinstance(args, str):
            raise subprocess.CalledProcessError(1, args)

    monkeypatch.setattr(stitch.subprocess, "run", fake_run)
    spec = stitch.StitchSpec(method="blend", deflare_scale=(1.0, 1.0))
    with pytest.raises(RuntimeError, match="no usable frames"):
        stitch.bake_lens_tracks("src.insv", spec, stitch.GAIN_DEFAULT,
                                0.0, 1.0, tmp_path)
    # Only extract attempts ran; the bake itself never started.
    assert calls and all(isinstance(c, str) for c in calls)
    assert "CLI| WARNING rim measure" in capsys.readouterr().out


def test_bake_seam_score_at_stills_level(tmp_path, monkeypatch):
    cache = tmp_path / "cache"; cache.mkdir()
    monkeypatch.setattr(stitch, "cache_dir", lambda: cache)
    real = stitch.deflare_rim_frame

    def small(fov, poly, scale, corr, centers, **kw):
        return real(fov, poly, scale, corr, centers,
                    size=256, center=128.0)

    monkeypatch.setattr(stitch, "deflare_rim_frame", small)
    fa, r = _ringed(seed=4)
    fb, _ = _ringed(seed=9)
    src = _make_dual_stream(tmp_path, fa, fb)
    spec = stitch.StitchSpec(method="blend", deflare_scale=(1.0, 1.0))
    out_a, _out_b = stitch.bake_lens_tracks(
        str(src), spec, (1.0, 1.0, 1.0), 0.0, 0.5, tmp_path)
    video = _first_frame(out_a, tmp_path, "lensA_out")
    # Stills reference: same frame, deflare then rim_blue_correct
    # (lens_equirects order), i.e. the stills rim stage itself.
    cv2 = __import__("cv2")
    plane = cv2.imread(str(stitch.deflare_frame(
        spec.lens_fov_a, spec.deflare_poly, 1.0, size=256,
        center=128.0)))[:, :, 0].astype(float)
    proc = fa.astype(float)
    proc[:, :, 0] = np.clip(proc[:, :, 0] - plane, 0, 255)
    still = rim_blue_correct(proc.astype(np.uint8))
    raw_excess = _band_excess(fa, r)
    stills_excess = _band_excess(still, r)
    video_excess = _band_excess(video, r)
    assert raw_excess > stills_excess + 20.0  # fixture really is ringed
    assert abs(video_excess - stills_excess) <= TOL
