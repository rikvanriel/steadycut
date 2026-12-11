"""Stitch cache filenames must fit NAME_MAX (255 bytes).

Short-segment renders at window starts 548/550/552 were refused with
Errno 36 after the sync/framing/rim-measure overhead: the per-start
10-bin deflare scale measured there serializes (json.dumps, full
float reprs) into a deflare key long enough that the rim carrier's
.json sidecar component reaches 256 bytes, one over the limit (the
.png fits at exactly 255). The scale is measured at the window
start, so the refusal tracks the start's scale list, not the
segment duration. These pins use that exact scale list at the
production carrier size (2880); both legs raise OSError on the
pre-fix tree. Names that fit must keep their exact legacy spelling
(existing cache hits unchanged).
"""
import numpy as np
import pytest

import steadycut.render.stitch as stitch

# 10-bin scale measured at window starts 548, 550 and 552 (identical
# cached lists at those starts); serializes to a 222-char deflare key.
FAIL_SCALE = [1.4820322761088294, 1.9760430348117723, 1.9760430348117723,
              1.9760430348117723, 1.9760430348117723, 1.9760430348117723,
              1.9760430348117723, 1.9760430348117723, 1.9671069029745012,
              1.4641600124342866]
CENTERS = np.linspace(0.0, 1.0, 96)


def _stub_carrier_compute(monkeypatch):
    """Real 2880 naming, cheap pixels: zero fields at carrier size,
    tiny PNG on disk (callers here never read carrier pixels back
    except measure_rim_corr, which resizes). Returns the real
    cv2.imwrite for extract fakes to write frames with."""
    import cv2
    real_imwrite = cv2.imwrite
    monkeypatch.setattr(
        stitch, "_deflare_excess",
        lambda poly, scale, size, center: np.zeros((size, size),
                                                   np.float32))
    monkeypatch.setattr(
        stitch, "rim_field",
        lambda shape, centers, corr: np.zeros(shape[:2], np.float32))
    monkeypatch.setattr(
        cv2, "imwrite",
        lambda path, img: real_imwrite(
            path, np.zeros((2, 2, 3), np.uint8)))
    return real_imwrite


def _names_fit(path):
    assert len(path.name.encode()) <= 255
    assert len(path.with_suffix(".json").name.encode()) <= 255


def test_failing_start_scale_names_fit_and_keep_fitting_names(tmp_path,
                                                              monkeypatch):
    monkeypatch.setattr(stitch, "cache_dir", lambda: tmp_path)
    _stub_carrier_compute(monkeypatch)
    # Precondition (the discrimination): the legacy rim sidecar name
    # for this scale at size 2880 is 256 bytes.
    key = stitch._deflare_key(stitch.DEFLARE_POLY, FAIL_SCALE)
    legacy = f"deflare_{key}_rim123456789abc_2880.json"
    assert len(legacy.encode()) == 256

    paths = {}
    for start in (548.0, 550.0, 552.0):
        corr = np.full(len(CENTERS), start)  # distinct rim hash/start
        path, _info = stitch.deflare_rim_frame(
            stitch.LENS_FOV_A, stitch.DEFLARE_POLY, FAIL_SCALE, corr,
            CENTERS, size=2880)
        _names_fit(path)
        assert path.exists() and path.with_suffix(".json").exists()
        paths[start] = path
    assert len({p.name for p in paths.values()}) == 3

    plain = stitch.deflare_frame(stitch.LENS_FOV_A, stitch.DEFLARE_POLY,
                                 FAIL_SCALE, size=2880)
    assert len(plain.name.encode()) <= 255 and plain.exists()

    # Names that fit keep their exact legacy spelling.
    corr = np.zeros(len(CENTERS))
    scalar_rim, _ = stitch.deflare_rim_frame(
        stitch.LENS_FOV_A, stitch.DEFLARE_POLY, 1.0, corr, CENTERS,
        size=2880)
    rhash = stitch._rim_hash(corr, CENTERS)
    assert scalar_rim.name == (
        f"deflare_5.39_-7.2_9.36_-0.85_x1.000_rim{rhash}_2880.png")
    scalar_plain = stitch.deflare_frame(
        stitch.LENS_FOV_A, stitch.DEFLARE_POLY, 1.0, size=2880)
    assert scalar_plain.name == "deflare_5.39_-7.2_9.36_-0.85_x1.000_2880.png"

    # Key content is unchanged, only the encoding bounded: a scale
    # differing in the last bin is a different carrier.
    other = list(FAIL_SCALE)
    other[-1] = 1.5
    path_other, _ = stitch.deflare_rim_frame(
        stitch.LENS_FOV_A, stitch.DEFLARE_POLY, other, corr, CENTERS,
        size=2880)
    _names_fit(path_other)
    assert path_other != scalar_rim


def test_overlong_key_and_many_seam_names_stay_bounded_and_distinct(
        tmp_path, monkeypatch):
    monkeypatch.setattr(stitch, "cache_dir", lambda: tmp_path)
    _stub_carrier_compute(monkeypatch)
    corr = np.zeros(len(CENTERS))
    # 30-bin scale: the legacy key alone blows past 255 before the
    # rim/size tokens; two scales differing only in the final bin
    # (past any readable-prefix truncation) must not collide.
    long_a = [1.9760430348117723] * 30
    long_b = list(long_a)
    long_b[-1] = 1.5
    pa, _ = stitch.deflare_rim_frame(
        stitch.LENS_FOV_A, stitch.DEFLARE_POLY, long_a, corr, CENTERS,
        size=2880)
    pb, _ = stitch.deflare_rim_frame(
        stitch.LENS_FOV_A, stitch.DEFLARE_POLY, long_b, corr, CENTERS,
        size=2880)
    _names_fit(pa)
    _names_fit(pb)
    assert pa != pb and pa.exists() and pb.exists()

    # Leveling keys carry one step triple per seam: unbounded in the
    # seam count on the legacy spelling (cv2.imwrite silently
    # returns False there rather than raising).
    spec = stitch.StitchSpec(method="blend")
    steps = {512 + 16 * i: [1.0, 2.0, 3.0] for i in range(40)}
    pp, nn, cert = stitch.leveling_frames(spec, steps, size=360)
    assert cert["applied"] is True
    for p in (pp, nn):
        assert len(p.name.encode()) <= 255 and p.exists()


def test_short_segment_bake_at_failing_start_constructs(tmp_path,
                                                        monkeypatch):
    """Integration (test_seek_precision monkeypatch pattern): a 2 s
    bake at start 548 with the measured scale list reaches the
    ffmpeg graph instead of dying on the sidecar name."""
    cache = tmp_path / "cache"
    cache.mkdir()
    monkeypatch.setattr(stitch, "cache_dir", lambda: cache)
    real_imwrite = _stub_carrier_compute(monkeypatch)
    seen = {}

    def fake_run(args, **kwargs):
        if isinstance(args, str):  # rim-measure frame extract
            real_imwrite(args.split()[-1],
                         np.full((64, 64, 3), 170, np.uint8))
            return None
        seen["args"] = args
        return None

    monkeypatch.setattr(stitch.subprocess, "run", fake_run)
    spec = stitch.StitchSpec(
        method="blend", deflare_scale=(FAIL_SCALE, FAIL_SCALE))
    stitch.bake_lens_tracks("src.insv", spec, stitch.GAIN_DEFAULT,
                            548.0, 2.0, tmp_path)
    cache_inputs = [a for a in seen["args"]
                    if str(a).startswith(str(cache))
                    and str(a).endswith(".png")]
    assert len(cache_inputs) == 2  # one rim carrier per lens
    for a in cache_inputs:
        p = stitch.Path(a)
        _names_fit(p)
        assert p.exists() and p.with_suffix(".json").exists()
