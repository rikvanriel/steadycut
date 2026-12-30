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
   points with no new inputs. The hermetic legs below therefore use
   rim_blue_correct itself as their stills reference -- stated, not
   silently dropped. (S0 measured both merges at <=5 DN B-R excess
   on rim-corrected equirects; the sphere-merge comparison itself
   is the env-gated comparison below.)

4. real footage: env-gated, CI-safe. With STEADYCUT_TEST_INSV
   pointing at a real .insv (the footage env convention already used
   by the camera / renderer tests in this repo), sphere_still and
   the video probe (tone_fields lobes at the same instant,
   single-band video_step_probe merge) run on identical scenes --
   same source, instant, gain and per-lens equirect pair -- and
   both steps are measured with measure_step_on_seam at the routed
   polyline (offset by the seam bias, as delivered), not at the
   meridian scalar: when the routed seam deviates from its
   meridian, a scalar window can sit inside the routed blend ramp
   and read ramp interior as a tone step. Plateau windows and
   instants are parameterized
   (STEADYCUT_SEAM_PARITY_PLATEAUS / _TIMES), defaulting to plateau
   windows (24, 64) and (24, 40) at instants 548 and 553.5 s, so a
   wider sweep such as "40-120,120-300" needs no harness rewrite;
   every window follows the routed polyline and starts at or
   beyond the routed-ramp inner-edge floor (see _RAMP_PX below),
   so no default window reads ramp interior. Measurement is per
   meridian seam (512/1536), full rows and the top quarter.
   A JSON report with a verdict per cell (video mean|BGR| <=
   stills) is written to STEADYCUT_SEAM_PARITY_REPORT or the test
   tmp dir; this leg asserts only that the cells were computed,
   never a parity PASS -- a caller asserts a verdict from the
   report. Without the footage env (or the file) the leg skips
   with its reason, never silently passes. Not measured here: the
   plateau dx/dy instrument and the formal
   delivered-vs-single-lens duplicate hunt.

TOL = 5 DN: the S0 stills band20/peak excess range on real footage
was 0..5 DN, so video within 5 DN of stills (either side) is at
stills level. All legs fail on the pre-fold tree because the folded
carriers do not exist there; the score leg's stills reference needs
the fold, so its parent-tree failure is setup, not discrimination.
"""
import json
import os
import shutil
import subprocess
from pathlib import Path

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


# --- Env-gated real-footage sphere-merge parity --------------------
#
# Footage env: STEADYCUT_TEST_INSV, the convention already used by
# test_factory / test_world_holder / test_proxy in this repo (a real
# .insv path). No env -> skip with reason (CI-safe, never import-error:
# every heavy import below is inside the test). Selection envs, all
# optional: STEADYCUT_SEAM_PARITY_PLATEAUS ("40-120,120-300"),
# STEADYCUT_SEAM_PARITY_TIMES ("548,553.5"),
# STEADYCUT_SEAM_PARITY_REPORT (JSON path; default: tmp_path).
# Default plateau windows (24, 64) + (24, 40); default instants
# 548.0 and 553.5 s. A wider sweep such as "40-120,120-300" plugs
# in through STEADYCUT_SEAM_PARITY_PLATEAUS. Every window follows
# the routed polyline -- and that alone is not enough: a window
# can follow the polyline yet lie inside the routed ramp. The
# delivered ramp is route_weight's ramp (seam_route.route_weight,
# ramp_px=46 by default); both serving builds call route_weight
# without ramp_px (sphere_still's build in stitch.py and this
# leg's weight build below), so 46 px is the delivered ramp width
# here, not a leg tunable. Its half-width is 23 px, so a plateau
# whose inner edge is below 24 px starts inside the ramp and its
# median reads ramp interior. The floor is therefore derived from
# the ramp: half-width + _RAMP_MARGIN_PX, where the 1 px margin
# covers int() truncation of the float polyline in
# measure_step_on_seam. _validate_plateau enforces the floor by
# construction, in _parse_plateaus and in the measurement helper,
# so neither env-selected nor direct-call windows can re-enter
# the ramp. The verdict never comes from a meridian scalar
# measurement, whose window can sit inside the routed ramp.

_REAL_ENV = "STEADYCUT_TEST_INSV"
_PLATEAU_ENV = "STEADYCUT_SEAM_PARITY_PLATEAUS"
_TIMES_ENV = "STEADYCUT_SEAM_PARITY_TIMES"
_REPORT_ENV = "STEADYCUT_SEAM_PARITY_REPORT"
_RAMP_PX = 46
_RAMP_MARGIN_PX = 1
_PLATEAU_INNER_FLOOR_PX = _RAMP_PX // 2 + _RAMP_MARGIN_PX
_DEFAULT_PLATEAUS = [(24, 64), (24, 40)]
_DEFAULT_TIMES = [548.0, 553.5]
_REAL_SEAMS = (512, 1536)
_REAL_BANDS = (("full", slice(None)), ("topq", slice(0, 256)))
_ROUTED_WINDOW = "routed_polyline"


def _validate_plateau(plateau):
    """Plateau window (inner, outer) with its inner edge at or
    beyond the routed-ramp floor (_PLATEAU_INNER_FLOOR_PX).
    Raises ValueError below the floor: such a window starts
    inside the 46 px routed ramp (half-width 23 px) and reads
    ramp interior instead of the plateau step, even when it
    follows the routed polyline."""
    lo, hi = plateau
    if lo < _PLATEAU_INNER_FLOOR_PX:
        raise ValueError(
            f"plateau {plateau!r} inner edge {lo} is below the "
            f"routed-ramp floor {_PLATEAU_INNER_FLOOR_PX} "
            f"(ramp_px/2 + margin = {_RAMP_PX}/2 + "
            f"{_RAMP_MARGIN_PX}); it would read ramp interior")
    return (lo, hi)


def _parse_plateaus(raw=None):
    """Plateau windows for the real-footage leg: env string
    "lo-hi,lo-hi" or the defaults [(24, 64), (24, 40)]. Wider sweep
    windows (40-120 / 120-300) plug in through the env without a
    harness rewrite. Every window, default or env-selected, must
    clear _validate_plateau's routed-ramp inner-edge floor."""
    if raw is None:
        raw = os.environ.get(_PLATEAU_ENV, "")
    if raw is None or not str(raw).strip():
        return [_validate_plateau(p) for p in _DEFAULT_PLATEAUS]
    out = []
    for part in str(raw).split(","):
        part = part.strip()
        if not part:
            continue
        lo_s, sep, hi_s = part.partition("-")
        if not sep:
            raise ValueError(f"bad plateau {part!r}: want 'lo-hi'")
        lo, hi = int(lo_s.strip()), int(hi_s.strip())
        if not 0 < lo < hi:
            raise ValueError(f"bad plateau {part!r}: want 0 < lo < hi")
        out.append(_validate_plateau((lo, hi)))
    if not out:
        raise ValueError(f"bad {_PLATEAU_ENV}={raw!r}: no plateau windows")
    return out


def _parse_times(raw=None):
    """Scene instants for the real-footage leg: env string "t,t,..."
    or the default instants [548.0, 553.5]."""
    if raw is None:
        raw = os.environ.get(_TIMES_ENV, "")
    if raw is None or not str(raw).strip():
        return list(_DEFAULT_TIMES)
    out = [float(p) for p in str(raw).split(",") if p.strip()]
    if not out:
        raise ValueError(f"bad {_TIMES_ENV}={raw!r}: no instants")
    return out


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return o


def _meanabs_dn(step):
    return float(np.mean(np.abs(np.asarray(step, dtype=float))))


def _routed_polyline_for(polys, sx):
    """Routed polyline for meridian sx, or None when routing gave
    no polyline for that seam. Verdict callers must not substitute
    the meridian scalar for a missing polyline: the scalar window
    can sit inside the routed ramp and manufacture a step."""
    if not polys or sx not in polys:
        return None
    return np.asarray(polys[sx], dtype=float)


def _measure_step_at_routed_seam(img, polys, sx, plateau=(24, 64),
                                 rows=slice(None)):
    """Primary seam-step measurement: AT the routed polyline for
    meridian sx, plateau windows following the delivered seam.

    rows slices the image and the polyline alike, so a band
    measures the polyline segment delivered in those rows. Returns
    (step, window) with window naming the routed measurement for
    the report. Raises ValueError when no routed polyline exists
    for sx -- never falls back to the meridian scalar, whose
    window can sit inside the 46 px routed ramp and read ramp
    interior as a step instead of the delivered seam step. The
    plateau must also clear the ramp inner-edge floor
    (_validate_plateau): following the polyline does not rescue
    a window that starts inside the ramp."""
    plateau = _validate_plateau(plateau)
    poly = _routed_polyline_for(polys, sx)
    if poly is None:
        raise ValueError(f"no routed polyline for seam {sx}")
    step = stitch.measure_step_on_seam(
        img[rows], poly[rows], plateau=plateau)
    return step, _ROUTED_WINDOW


def _fitted_spec_for(source):
    """StitchSpec from the body's fitted registry optics profile (the
    same profile the CLI serves for this body): the serial comes from
    the file trailer via registry.file_camera, then
    optics_select.select_optics itself serves the fitted entry. The
    optics_for scan below is only a pre-check, with the same
    full-globe filter select_optics applies, to decide the skip; it
    writes nothing and picks nothing. Building the spec from the
    returned profile follows steadycut.py's serving spec build, so a
    deflare_poly / gain_default the fitted entry lacks carries over
    from the other stored profiles exactly as it does for the CLI.
    Read-only; skips with a reason when the body has no fitted
    profile -- never guesses a pair for a body that was not fitted."""
    try:
        from steadycut.ingest.cameras.registry import file_camera, optics_for
        from steadycut.render.optics_select import (derive_seam_bias,
                                                    select_optics)
        from steadycut.render.sphere_maps import full_globe_ok
        cam = file_camera(source)
    except Exception as exc:
        pytest.skip(f"cannot identify camera for {_REAL_ENV}={source}: {exc}")
    serial = cam.get("serial")
    if not serial or serial == "missing":
        pytest.skip(f"no camera serial in trailer of {source}; "
                    "real-footage parity leg needs a fitted body profile")
    fitted = [q for q in optics_for(serial, cam.get("fw"))
              if q.get("fitted") and q.get("status") != "superseded"
              and "fov_a" in q and "fov_b" in q
              and full_globe_ok(q["fov_a"], q["fov_b"])[0]]
    if not fitted:
        pytest.skip(f"no fitted optics profile in registry for this body "
                    f"({_REAL_ENV}={source}); the real-footage leg runs on "
                    "the serving fitted profile, never a guessed pair")
    # The pre-check filter above is select_optics' fitted filter, so
    # this call takes that branch's early return: no frame extraction
    # and no registry writes.
    prof, _fresh = select_optics(source, serial, cam.get("fw"), True)
    import dataclasses
    spec = stitch.StitchSpec(
        method="blend", seam="routed",
        lens_fov_a=float(prof["fov_a"]), lens_fov_b=float(prof["fov_b"]),
        optics_id=prof.get("id"), fov_source=prof.get("fov_source"),
        superseded_optics=tuple(prof.get("superseded_optics") or ()))
    if prof.get("deflare_poly"):
        spec = dataclasses.replace(
            spec, deflare_poly=tuple(prof["deflare_poly"]))
    if prof.get("roll_b_deg"):
        spec = dataclasses.replace(spec, roll_b_deg=float(prof["roll_b_deg"]))
    if prof.get("yaw_b_deg"):
        spec = dataclasses.replace(spec, yaw_b_deg=float(prof["yaw_b_deg"]))
    bias = float(derive_seam_bias(prof, ramp_deg=spec.ramp_deg))
    if bias:
        spec = dataclasses.replace(spec, seam_bias_deg=bias)
    info = {"prof_id": prof.get("id"), "fov_a": spec.lens_fov_a,
            "fov_b": spec.lens_fov_b, "roll_b_deg": spec.roll_b_deg,
            "yaw_b_deg": spec.yaw_b_deg, "seam_bias_deg": spec.seam_bias_deg,
            "deflare_poly": list(spec.deflare_poly),
            "gain_default": (list(prof["gain_default"])
                             if prof.get("gain_default") else None)}
    return spec, info


def test_real_footage_leg_parameters_and_fitted_spec(tmp_path, monkeypatch):
    """Hermetic pins for the real-footage leg: plateau/instant
    defaults are (24,64)+(24,40) at 548/553.5 s, wider sweep windows
    and other instants plug in via the env strings, and the fitted
    spec serves the same profile the CLI serves (pin below)."""
    assert _parse_plateaus("") == [(24, 64), (24, 40)]
    assert _parse_plateaus("") == list(_DEFAULT_PLATEAUS)
    assert _parse_plateaus("40-120,120-300") == [(40, 120), (120, 300)]
    assert _parse_plateaus("24-64") == [(24, 64)]
    assert _parse_times("") == [548.0, 553.5]
    assert _parse_times("548,553.5") == [548.0, 553.5]
    with pytest.raises(ValueError):
        _parse_plateaus("40-10")
    with pytest.raises(ValueError):
        _parse_plateaus("wide")
    # Inner edges below the ramp floor (24 px) are rejected by
    # construction, including the (10, 40) / (14, 20) plateau pairs
    # and (23, 40), which clears the bare half-width but not its
    # 1 px truncation margin.
    for bad in ("10-40", "14-20", "23-40"):
        with pytest.raises(ValueError, match="routed-ramp floor"):
            _parse_plateaus(bad)

    # Fitted-spec pin: the most recently recorded fitted entry opens
    # coverage holes (its FOVs sum below 360), so serving must skip
    # it for the older full-globe fitted entry; and the deflare_poly
    # / gain_default stored on a non-fitted profile must carry over
    # to that fitted serving. Picking the last fitted entry directly,
    # without the full-globe filter or the carry-over, serves the
    # hole pair with the stock deflare instead. Synthetic serial and
    # profile values, fixture registry under tmp XDG dirs, frame
    # extraction rigged to fail: the fitted branch must serve
    # without ever extracting a frame.
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    from steadycut.ingest.cameras import registry as reg
    import steadycut.render.optics_select as optics_select
    from steadycut.render.optics_select import derive_seam_bias
    from steadycut.render.optics_select import select_optics
    serial = "SYNTHPARITY1"
    reg.record_measured(serial, model="Insta360 X4", fw="v1")
    stored = reg.record_optics(
        serial, {"fov_a": 184.0, "fov_b": 186.5, "fw": "v1",
                 "deflare_poly": [1.0, 2.0, 3.0],
                 "gain_default": [1.1, 1.2]},
        serial_known=True)
    stored_id = stored["optics"][-1]["id"]
    good = reg.record_fitted_optics(serial, {
        "fov_a": 191.5, "fov_b": 193.25, "fw": "v1", "status": "confirmed",
        "roll_b_deg": 2.1, "yaw_b_deg": -0.9,
        "rim_onset_a_deg": 90.0, "rim_onset_b_deg": 98.0})
    good_id = good["optics"][-1]["id"]
    hole = reg.record_fitted_optics(serial, {
        "fov_a": 170.0, "fov_b": 170.0, "fw": "v1", "status": "confirmed",
        "roll_b_deg": 9.9, "yaw_b_deg": 9.9})
    hole_id = hole["optics"][-1]["id"]
    assert good_id != hole_id
    monkeypatch.setattr(
        reg, "file_camera",
        lambda source: {"serial": serial, "fw": "v1"})

    def _boom(source, times=(10.0, 30.0, 60.0)):
        raise AssertionError("fitted serving must not extract frames")

    monkeypatch.setattr(optics_select, "_frames", _boom)
    spec, info = _fitted_spec_for("clip.insv")
    prof, fresh = select_optics("clip.insv", serial, "v1", True)
    assert fresh is False
    assert (spec.lens_fov_a, spec.lens_fov_b) == (191.5, 193.25)
    assert (spec.lens_fov_a, spec.lens_fov_b) == (prof["fov_a"], prof["fov_b"])
    assert spec.optics_id == good_id == prof["id"]
    assert spec.fov_source == "stored-fitted"
    assert spec.deflare_poly == (1.0, 2.0, 3.0)
    assert spec.deflare_poly == tuple(prof["deflare_poly"])
    assert info["gain_default"] == [1.1, 1.2] == list(prof["gain_default"])
    assert (spec.roll_b_deg, spec.yaw_b_deg) == (2.1, -0.9)
    assert spec.seam_bias_deg == float(
        derive_seam_bias(prof, ramp_deg=spec.ramp_deg)) != 0.0
    assert set(spec.superseded_optics) == {stored_id, hole_id}
    assert info["prof_id"] == good_id


def test_routed_measurement_recovers_step_at_offset_seam():
    """Hermetic pin for the verdict window: a step delivered by a
    46 px ramp centred on the routed seam is recovered within
    1 DN by measuring at the routed polyline, for EVERY default
    plateau and at BOTH routed offsets (+18 px from the 512
    meridian and -12 px from the 1536 meridian). Following the
    polyline alone is not enough: a (14, 20) secondary
    follows the polyline yet lies entirely inside the ramp and
    reads 29.0 DN for the 40 DN step, and a (10, 40)
    primary recovered here only because a majority of its window
    falls outside the ramp, so its median lands on the plateau
    for this flat synthetic profile. The measurement helper
    therefore rejects inner edges below the ramp floor by
    construction, and the defaults start at the floor. The
    legacy meridian-scalar (10, 40) measurement, called directly
    on stitch.measure_step_on_seam as the pre-fix scalar path
    did, mismeasures the same delivered step at both offsets."""
    h, w = 48, 2048
    xs = np.arange(w, dtype=float)
    for meridian, offset in ((512, 18), (1536, -12)):
        routed_x = meridian + offset
        # 46 px linear ramp centred on the routed seam: flat 100
        # left, flat 140 right, true plateau step 40 DN/channel.
        ramp = np.clip((xs - (routed_x - 23)) / 46.0, 0, 1)
        profile = 100.0 + 40.0 * ramp
        img = np.tile(profile[None, :, None], (h, 1, 3)).astype(np.uint8)
        polys = {meridian: np.full(h, float(routed_x))}
        for plateau in _parse_plateaus(""):
            step, window = _measure_step_at_routed_seam(
                img, polys, meridian, plateau=plateau)
            assert window == _ROUTED_WINDOW == "routed_polyline"
            assert all(abs(v - 40.0) <= 1.0 for v in step), (
                meridian, offset, plateau, step)
        # A band measures its own polyline segment, same step.
        top_step, top_window = _measure_step_at_routed_seam(
            img, polys, meridian, plateau=_DEFAULT_PLATEAUS[0],
            rows=slice(0, 24))
        assert top_window == _ROUTED_WINDOW
        assert all(abs(v - 40.0) <= 1.0 for v in top_step)
        # The legacy meridian-scalar (10, 40) path mismeasures
        # the same delivered step: its window sits across the
        # ramp interior, not past it.
        scalar = stitch.measure_step_on_seam(
            img, meridian, plateau=(10, 40))
        assert all(v <= 35.0 for v in scalar)
        routed_primary, _ = _measure_step_at_routed_seam(
            img, polys, meridian, plateau=_DEFAULT_PLATEAUS[0])
        assert all(s - v > 5.0 for s, v in zip(routed_primary, scalar))
        # Inner edges below the ramp floor are rejected by the
        # measurement helper itself, even at the routed polyline.
        for bad in ((10, 40), (14, 20), (23, 40)):
            with pytest.raises(ValueError, match="routed-ramp floor"):
                _measure_step_at_routed_seam(
                    img, polys, meridian, plateau=bad)
        # No routed polyline: refuse, never substitute the scalar.
        with pytest.raises(ValueError, match="no routed polyline"):
            _measure_step_at_routed_seam(img, {}, meridian)
        with pytest.raises(ValueError, match="no routed polyline"):
            _measure_step_at_routed_seam(img, None, meridian)


@pytest.mark.skipif(not os.environ.get(_REAL_ENV),
                    reason="set STEADYCUT_TEST_INSV to a real .insv "
                           "for the real-footage seam-parity leg")
def test_real_footage_seam_parity_env_gated(tmp_path):
    """Production sphere_still vs video probe on identical scenes.

    Identical = same source file, instant, measured gain, spec and
    per-lens equirect pair: sphere_still keeps its equirects
    (keep_equirects_dir), tone_fields lobes at the same instant are
    applied to that pair (A + posA - negA, as the CLI filtergraph
    does), and video_step_probe single-band-merges it under a
    routed+bias weight built to mirror sphere_still's own (see the
    weight build below). Both merged images are then measured
    with measure_step_on_seam at the routed polyline for every
    selected plateau, full rows and top quarter; the verdict
    never comes from the meridian scalar, whose window can sit
    inside the routed ramp when the routed seam deviates from
    its meridian. Writes the JSON report (per-cell verdict:
    PASS iff video mean|BGR| <= stills)
    and asserts only that every cell was computed -- no parity
    PASS is asserted here; a caller asserts a verdict from the
    report.
    """
    src = os.environ.get(_REAL_ENV, "")
    if not Path(src).exists():
        pytest.skip(f"needs Insta360 fixture file: {src} "
                    f"(set {_REAL_ENV} to override)")
    plateaus = _parse_plateaus()
    times = _parse_times()
    spec, specinfo = _fitted_spec_for(src)
    cv2 = __import__("cv2")
    from steadycut.render.seam_route import route_both, route_weight
    from steadycut.render.sphere_maps import blend_weight, offset_polylines

    report = {
        "protocol": "routed-polyline-following plateau windows, "
                    "primary (24,64) secondary (24,40), both inner "
                    "edges at the routed-ramp floor; verdicts "
                    "measured at the delivered routed seam, never "
                    "the meridian scalar; wider sweeps via "
                    "STEADYCUT_SEAM_PARITY_PLATEAUS at 548/553.5 s",
        "source": src, "footage_env": _REAL_ENV,
        "plateau_env": _PLATEAU_ENV, "times_env": _TIMES_ENV,
        "spec": specinfo, "plateaus": [list(p) for p in plateaus],
        "times": times, "scenes": {}, "verdicts": [],
    }
    agg = {}
    for t in times:
        gain = tuple(float(v) for v in stitch.measure_gain(src, float(t)))
        eqdir = tmp_path / f"eq_t{t:g}"
        still_path = stitch.sphere_still(
            src, spec, float(t), gain=gain,
            keep_equirects_dir=str(eqdir), repair=False)
        still = cv2.imread(str(still_path))
        ea = cv2.imread(str(eqdir / "eqA.png"))
        eb = cv2.imread(str(eqdir / "eqB.png"))
        assert still is not None and ea is not None and eb is not None
        # Video probe: own-tone lobes at the same instant on the
        # same equirect pair, single-band merged (production probe).
        tone, tone_info = stitch.tone_fields(src, spec, gain, float(t))
        pos_a, neg_a, pos_b, neg_b = (
            cv2.imread(str(p), cv2.IMREAD_UNCHANGED).astype(np.float32)
            for p in tone)
        ea_v = np.clip(ea.astype(np.float32) + pos_a - neg_a, 0, 255)
        eb_v = np.clip(eb.astype(np.float32) + pos_b - neg_b, 0, 255)
        # Routed+bias weight mirroring sphere_still's build in
        # stitch.py: blend_weight, then route_both polylines offset
        # by the seam bias and applied with route_weight. Known
        # coupling: there is no shared builder to call, and
        # sphere_still's seam_path branch is not mirrored here --
        # this leg's spec sets no seam_path, so the polylines are
        # routed on the same equirect pair sphere_still kept.
        wgt, _ = blend_weight(2048, 1024, spec.ramp_deg, spec.lens_fov_a,
                              spec.lens_fov_b,
                              seam_bias_deg=float(spec.seam_bias_deg))
        polys_raw = route_both(ea.astype(np.uint8), eb.astype(np.uint8))
        polys = None
        polys_median = {}
        if polys_raw:
            polys = offset_polylines(polys_raw,
                                     float(spec.seam_bias_deg), 2048)
            wgt = route_weight(polys, wgt)
            polys_median = {str(k): float(np.median(v))
                            for k, v in polys.items()}
        # The verdict window follows the delivered routed seam. No
        # routed polyline for a seam means no verdict for it: a
        # meridian-scalar substitute can sit inside the routed
        # ramp and manufacture a step, so skip rather than measure
        # at the scalar.
        if polys is None or any(
                _routed_polyline_for(polys, sx) is None
                for sx in _REAL_SEAMS):
            pytest.skip(
                "no routed polyline for a seam; the verdict window "
                "follows the routed seam, never the meridian scalar")
        # The probe returns its own primary-plateau steps with the
        # merged frame; the cells below re-measure every selected
        # plateau/band from that frame, so only the frame is kept.
        _, video, _per_row = stitch.video_step_probe(
            ea_v.astype(np.uint8), eb_v.astype(np.uint8), wgt,
            seams=_REAL_SEAMS, polylines=polys, plateau=plateaus[0])
        scene = {"t": float(t), "gain": list(gain),
                 "tone_info": _jsonable(tone_info),
                 "polys_median": polys_median, "cells": {}}
        for plateau in plateaus:
            pk = f"plateau{plateau[0]}_{plateau[1]}"
            scene["cells"][pk] = {}
            for sx in _REAL_SEAMS:
                scene["cells"][pk][str(sx)] = {}
                for bname, rows in _REAL_BANDS:
                    # Verdict measurement AT the routed polyline,
                    # for stills and video alike; the window name
                    # travels into every cell of the report.
                    s_step, s_window = _measure_step_at_routed_seam(
                        still, polys, sx, plateau=plateau, rows=rows)
                    v_step, v_window = _measure_step_at_routed_seam(
                        video, polys, sx, plateau=plateau, rows=rows)
                    assert s_window == v_window == _ROUTED_WINDOW
                    sm, vm = _meanabs_dn(s_step), _meanabs_dn(v_step)
                    scene["cells"][pk][str(sx)][bname] = {
                        "window": s_window,
                        "stills": s_step, "video": v_step,
                        "stills_meanabs_dn": round(sm, 4),
                        "video_meanabs_dn": round(vm, 4),
                        "delta_video_minus_stills_dn": round(vm - sm, 4),
                        "verdict": "PASS" if vm <= sm else "FAIL"}
                    agg.setdefault((pk, bname), []).append((vm, sm))
        report["scenes"][f"t{t:g}"] = scene
    for (pk, bname), pairs in sorted(agg.items()):
        vm = float(np.mean([p[0] for p in pairs]))
        sm = float(np.mean([p[1] for p in pairs]))
        report["verdicts"].append({
            "window": _ROUTED_WINDOW,
            "plateau": pk, "band": bname, "n_cells": len(pairs),
            "video_meanabs_dn": round(vm, 4),
            "stills_meanabs_dn": round(sm, 4),
            "delta_video_minus_stills_dn": round(vm - sm, 4),
            "verdict": "PASS" if vm <= sm else "FAIL"})
    report_path = Path(os.environ.get(_REPORT_ENV, "")) \
        if os.environ.get(_REPORT_ENV) else tmp_path / "seam_parity_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=1, sort_keys=True))
    print(f"seam-parity real-footage report: {report_path}")
    # Harness assertions only: every requested cell computed. The
    # parity verdicts are reported in the artifact, not asserted --
    # a caller asserts a verdict from the report (module docstring).
    assert report_path.exists()
    assert set(report["scenes"]) == {f"t{t:g}" for t in times}
    assert report["plateaus"] == [list(p) for p in plateaus]
    assert report["verdicts"] and all(
        v["window"] == _ROUTED_WINDOW
        and v["n_cells"] == len(times) * len(_REAL_SEAMS)
        for v in report["verdicts"])
    for scene in report["scenes"].values():
        for pk, by_seam in scene["cells"].items():
            for by_band in by_seam.values():
                for cell in by_band.values():
                    assert cell["window"] == _ROUTED_WINDOW
                    assert len(cell["stills"]) == 3
                    assert len(cell["video"]) == 3
                    assert all(np.isfinite(cell["stills"] + cell["video"]))
                    assert cell["verdict"] in ("PASS", "FAIL")

