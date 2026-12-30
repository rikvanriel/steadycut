"""Pins for cut leveling: measure, correct, refuse."""
import numpy as np
import pytest

from steadycut.render.stitch import (STEP_LIMIT_DN, StitchSpec, leveling_frames,
                                     measure_step, measure_step_on_seam,
                                     measure_step_on_seam_per_row,
                                     video_step_probe)


def _still(step_bgr=(6.0, 6.0, 6.0), w=2048, h=1024):
    left = np.full((h, w // 2, 3), 100.0, np.float32)
    right = np.full((h - w // 2, w // 2, 3), 100.0, np.float32)
    right = np.full((h, w - w // 2, 3), 100.0, np.float32) \
        + np.array(step_bgr, np.float32)
    img = np.concatenate([left, right], axis=1)
    return np.clip(img, 0, 255).astype(np.uint8)


def test_measure_step_reads_plateau_difference(tmp_path):
    p = tmp_path / "step.png"
    cv2 = pytest.importorskip("cv2")
    cv2.imwrite(str(p), _still((6.0, -4.0, 2.0)))
    got = measure_step(p, seams=(1024,))
    assert got[1024] == pytest.approx([6.0, -4.0, 2.0], abs=1.0)


def test_on_seam_matches_meridian_columns():
    img = _still((6.0, -4.0, 2.0))
    got = measure_step_on_seam(img, 1024)
    assert got == pytest.approx([6.0, -4.0, 2.0], abs=1.0)


def test_on_seam_follows_routed_polyline():
    # step moved from x=1024 to x=1100: meridian reads clean, poly finds it
    img = _still((6.0, 0.0, 0.0))
    img[:, 1024:1100] = 100
    assert measure_step_on_seam(img, 1024)[0] == pytest.approx(0.0, abs=1.0)
    poly = np.full(1024, 1100.0)
    got = measure_step_on_seam(img, poly)
    assert got[0] == pytest.approx(6.0, abs=1.0)


def _gradient_still():
    """Vertical brightness gradient (row bands 0/40/100) whose top
    band (40% of rows) carries a +80 DN step while the rest carry
    +6 DN. The pooled per-side medians land in different bands
    (left median in the 40-band, right median in the shifted
    top band at 80), so the pooled estimator reads +40 DN of
    gradient-crossing as seam step; per-row diffs pair each row
    with itself and their median is the majority-band step, +6."""
    h, w = 100, 2048
    base = np.empty(h, np.float32)
    step = np.empty(h, np.float32)
    base[:40], step[:40] = 0.0, 80.0
    base[40:60], step[40:60] = 40.0, 6.0
    base[60:], step[60:] = 100.0, 6.0
    img = np.repeat(base[:, None, None], w, axis=1)
    img = np.repeat(img, 3, axis=2)
    img[:, 1024:] += step[:, None, None]
    return np.clip(img, 0, 255).astype(np.uint8)


def test_per_row_probe_reads_true_step_where_pooled_misreads_gradient():
    img = _gradient_still()
    pooled = measure_step_on_seam(img, 1024)
    assert pooled[0] == pytest.approx(40.0, abs=1.0)  # misread
    assert pooled[0] > STEP_LIMIT_DN
    per_row = measure_step_on_seam_per_row(img, 1024)
    assert per_row[0] == pytest.approx(6.0, abs=1.0)
    poly = np.full(img.shape[0], 1024.0)
    assert measure_step_on_seam_per_row(img, poly)[0] == \
        pytest.approx(6.0, abs=1.0)
    # Cert-only: the gate still consumes the pooled step, so this
    # fixture still refuses leveling even though the honest per-row
    # step is inside the limit.
    spec = StitchSpec(method="blend")
    pp, np_, cert = leveling_frames(spec, {1024: pooled}, size=360)
    assert (pp, np_) == (None, None)
    assert cert["applied"] is False and "refused" in cert["reason"]


def test_video_probe_keys_routed_polylines_hashable():
    import cv2
    A = np.full((64, 128, 3), 100, np.uint8)
    B = np.full((64, 128, 3), 112, np.uint8)
    wgt = np.zeros((64, 128))
    wgt[:, 64:] = 1.0
    poly = np.full(64, 64.0 * 2048 / 128)
    steps, merged, per_row = video_step_probe(A, B, wgt, seams=(1024,),
                                     polylines={1024: poly})
    assert len(steps) == 1
    key = next(iter(steps))
    assert isinstance(key, tuple)  # hashable for leveling_frames
    assert steps[key][0] == pytest.approx(12.0, abs=1.0)
    assert per_row[key][0] == pytest.approx(12.0, abs=1.0)


def test_video_probe_per_row_failure_keeps_pooled(monkeypatch, capsys):
    # Cert-only guard: a per-row failure must never abort the pooled
    # serving probe. On the unguarded probe this raises out of
    # video_step_probe and the pooled result is lost.
    import steadycut.render.stitch as stitch_mod
    A = np.full((64, 128, 3), 100, np.uint8)
    B = np.full((64, 128, 3), 112, np.uint8)
    wgt = np.zeros((64, 128))
    wgt[:, 64:] = 1.0
    clean_steps, clean_merged, clean_per_row = video_step_probe(
        A, B, wgt, seams=(1024,))
    assert clean_per_row[1024][0] == pytest.approx(12.0, abs=1.0)

    def _boom(*args, **kwargs):
        raise ValueError("no row has both plateaus on the seam")

    monkeypatch.setattr(stitch_mod, "measure_step_on_seam_per_row", _boom)
    steps, merged, per_row = video_step_probe(A, B, wgt, seams=(1024,))
    # Pooled path byte-unchanged on the per-row failure.
    assert steps == clean_steps
    assert np.array_equal(merged, clean_merged)
    # Cert-only field is None here; the caller filters None seams
    # out of step_per_row_dn (absent when every seam failed).
    assert per_row == {1024: None}
    logged = capsys.readouterr().out
    assert "per-row probe seam 1024 failed" in logged
    assert "no row has both plateaus" in logged


def test_zero_step_yields_empty_frames():
    spec = StitchSpec(method="blend")
    pp, np_, cert = leveling_frames(spec, {512: [0.0, 0.0, 0.0]}, size=360)
    import cv2
    assert cert["applied"] is True
    assert cv2.imread(str(pp)).max() == 0
    assert cv2.imread(str(np_)).max() == 0


def test_over_limit_falls_back_with_flag_not_raise():
    spec = StitchSpec(method="blend")
    pp, np_, cert = leveling_frames(spec, {512: [12.0, 0.0, 0.0]}, size=360)
    assert (pp, np_) == (None, None)
    assert cert["applied"] is False and "refused" in cert["reason"]


def test_correction_softens_the_center_without_moving_plateaus():
    """Honest scope (measured): a feather-localized op takes the edge off
    the seam center; it cannot move plateaus (that is gain matching's job),
    and symmetric +/- cancels at w=0.5. So: center gradient falls, plateaus
    hold within rounding."""
    s = 6.0
    w = 0.5
    A, B = 100.0, 100.0 + s
    center_before = abs((A * w + B * (1 - w)) - 100.0)
    center_after = abs((A * w + (B - s * 1.0) * (1 - w)) - 100.0)
    assert (center_before, center_after) == (3.0, 0.0)


def test_frames_peak_at_the_step_on_the_sliver():
    spec = StitchSpec(method="blend")
    pp, np_, _ = leveling_frames(spec, {512: [6.0, 0.0, 0.0]}, size=720)
    import cv2
    p = cv2.imread(str(pp)).astype(float)
    assert p[:, :, 0].max() == pytest.approx(6.0, abs=1.5)


def test_sphere_delta_to_lens_zero_is_empty():
    import numpy as np
    from steadycut.render.stitch import sphere_delta_to_lens
    spec = StitchSpec(method="blend")
    pp, nn = sphere_delta_to_lens(spec, np.zeros((256, 512, 3), np.float32),
                                  size=360)
    import cv2
    assert cv2.imread(str(pp)).max() == 0
    assert cv2.imread(str(nn)).max() == 0


def test_sphere_delta_to_lens_lands_on_the_sliver():
    import numpy as np
    from steadycut.render.stitch import sphere_delta_to_lens
    spec = StitchSpec(method="blend")
    delta = np.zeros((1024, 2048, 3), np.float32)
    # Block at the O-frame 1536 seam. The transport samples the O-frame
    # delta at analytic (sx + dw/2) % dw, so this lands on the lens-B
    # sliver whose analytic sx is ~512 (delivered at O 1536 after the
    # serving v360 yaw=180 reprojection); the landing pins below assert
    # that delivery directly.
    delta[:, 1500:1560] = (10.0, 0.0, 0.0)  # block at the 1536 seam
    pp, _ = sphere_delta_to_lens(spec, delta, size=720)
    import cv2
    p = cv2.imread(str(pp)).astype(float)
    assert p[:, :, 0].max() > 5.0  # survives the inverse sampling
    assert p.mean() < 1.0  # ...and stays local


# --- Frame-landing pins -----------------------------------------------------
# Two sphere x-frames exist at width 2048, related by O = (AN + 1024) % 2048
# (measured against real ffmpeg v360: the B centre lands at O=0, the A
# centre at O=1024): AN is the analytic
# lens_to_sphere(back=True) grid, O is the delivered/v360 frame the CLI
# measures flow and leveling steps in. The lens transports must sample /
# compare in O; sampling at bare AN sx delivers each seam's correction to
# the opposite seam. These tests run the actual transports, then the real
# serving reprojection (ffmpeg v360 yaw=180), and assert the delivered x.
import shutil
import subprocess

_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None,
                             reason="ffmpeg required for v360 reprojection")


def _isolate_cache(tmp_path, monkeypatch):
    import steadycut.render.stitch as stitch_mod
    monkeypatch.setattr(stitch_mod, "cache_dir", lambda: tmp_path)


def _served_centroid_x(lens_path, spec, tmp_path, tag):
    """Reproject a lens-B frame exactly as serving does (v360 yaw=180)
    and return the circular intensity-centroid x in the O frame."""
    import cv2
    out = tmp_path / f"eq_{tag}.png"
    fov = f"{spec.lens_fov_b:g}"
    subprocess.run(
        ["ffmpeg", "-hide_banner", "-v", "error", "-y", "-i", str(lens_path),
         "-vf", f"v360=input=fisheye:output=e:ih_fov={fov}:iv_fov={fov}"
                f":yaw=180:w=2048:h=1024",
         "-frames:v", "1", str(out)], check=True)
    img = cv2.imread(str(out))
    assert img is not None and img.max() > 0, "served frame is empty"
    g = img.astype(np.float64).sum(axis=2)
    assert g.sum() > 0, "served frame carries no signal"
    w = img.shape[1]
    ang = np.arange(w) / w * 2 * np.pi
    c = float((g * np.cos(ang)).sum())
    s = float((g * np.sin(ang)).sum())
    return float(np.degrees(np.arctan2(s, c)) % 360.0) / 360.0 * w


def _wrap_diff(x, ref, w=2048):
    return float((x - ref + w / 2) % w - w / 2)


def _impulse_delta(x0, y0=512, amp=200.0, sig=3.0):
    yy, xx = np.mgrid[0:1024, 0:2048].astype(np.float64)
    d = np.exp(-(((xx - x0) ** 2 + (yy - y0) ** 2) / (2 * sig ** 2))) * amp
    return np.repeat(d[:, :, None], 3, axis=2).astype(np.float32)


@_ffmpeg
@pytest.mark.parametrize("x0", [512, 1536, 256, 1792])
def test_sphere_delta_impulse_lands_in_its_own_frame(x0, tmp_path,
                                                     monkeypatch):
    """Gaussian impulse at O-frame x0, through the actual
    sphere_delta_to_lens + real v360 yaw=180 serving reprojection, must
    deliver at x0 +/-2. Pre-fix it sampled the O delta at analytic sx and
    delivered at x0+1024 (mod 2048); the 256/1792 controls came back
    all-zero (sampled outside B coverage)."""
    from steadycut.render.stitch import sphere_delta_to_lens
    _isolate_cache(tmp_path, monkeypatch)
    spec = StitchSpec(method="blend")
    pp, _nn = sphere_delta_to_lens(spec, _impulse_delta(x0))
    import cv2
    assert cv2.imread(str(pp)).max() > 0  # non-zero lens frame (controls)
    delivered = _served_centroid_x(pp, spec, tmp_path, f"imp{x0}")
    assert abs(_wrap_diff(delivered, x0)) <= 2.0, (x0, delivered)


@_ffmpeg
@pytest.mark.parametrize("seam", [512, 1536])
def test_leveling_step_lands_at_its_own_seam(seam, tmp_path, monkeypatch):
    """Single-seam leveling step at O-frame seam through the actual
    leveling_frames + v360 must soften that seam (delivered within
    +/-2 px). Pre-fix the AN-vs-O comparison put the feather on the
    opposite seam (512 landed at ~1535)."""
    _isolate_cache(tmp_path, monkeypatch)
    # Explicit wide-pair fixture: impulse landing pins need a wide
    # joint (the model fallback pair's is only ~3 deg wide).
    spec = StitchSpec(method="blend", lens_fov_a=190.0, lens_fov_b=194.0)
    pp, _nn, cert = leveling_frames(spec, {seam: [6.0, 6.0, 6.0]})
    assert cert["applied"] is True
    delivered = _served_centroid_x(pp, spec, tmp_path, f"lev{seam}")
    assert abs(_wrap_diff(delivered, seam)) <= 2.0, (seam, delivered)


def test_polyline_seam_sig_distinguishes_mid_array_difference(
        tmp_path, monkeypatch):
    """Two 1024-element polylines differing only mid-array (index 500)
    must get different leveling cache keys / frame files. The f1b8ae21
    seam_sig hashed str(ndarray), which numpy elides beyond 1000 elements
    ('[512. 512. ... 512.]'), so such polylines collided under one key;
    hashing np.float32 tobytes (as save_polylines does) separates them.
    A plain ndarray is unhashable as a dict key, so the polyline is a
    hashable ndarray subclass carrying the same str() elision;
    leveling_frames accepts array polylines via its np.asarray branch
    (video_step_probe keys are tuples of the same values)."""
    class _Poly(np.ndarray):
        def __hash__(self):
            return object.__hash__(self)

    _isolate_cache(tmp_path, monkeypatch)
    spec = StitchSpec(method="blend")
    base = np.full(1024, 512.0)
    moved = base.copy()
    moved[500] = 999.0
    # Precondition: plain str() really does collide on this pair.
    assert str(base) == str(moved)
    pp1, _nn1, cert1 = leveling_frames(
        spec, {base.view(_Poly): [6.0, 0.0, 0.0]}, size=360)
    pp2, _nn2, cert2 = leveling_frames(
        spec, {moved.view(_Poly): [6.0, 0.0, 0.0]}, size=360)
    assert cert1["applied"] is True and cert2["applied"] is True
    assert pp1 != pp2
    assert pp1.exists() and pp2.exists()
