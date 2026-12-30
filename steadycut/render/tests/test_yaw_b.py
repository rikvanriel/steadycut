"""Pins for the fitted B-lens yaw delta (yaw_b_deg).

Sign convention is ffmpeg v360's yaw parameter at lens B, measured by
dot probe: increasing the yaw parameter above 180 (wrapped, e.g.
+0.575deg -> yaw=-179.425) moves B content by -delta in azimuth
(-2048/360 px per deg at w=2048), matching the dose-response slope
-5.58 px/deg. The analytic fold applies yaw before roll (ffmpeg's
default ypr order, rorder never set) in lens_to_sphere and the
inverse order in build_maps.

Hermetic: synthetic dots/impulses/fixtures only, no camera media.
Cache dirs are isolated per test.
"""
import shutil
import subprocess

import numpy as np
import pytest

import steadycut.render.stitch as stitch_mod
from steadycut.render.sphere_maps import build_maps, lens_to_sphere
from steadycut.render.stitch import StitchSpec
from steadycut.ingest.cameras.insta360_x4 import PROFILE as _X4

MODEL_FA, MODEL_FB = _X4.lens.fov_pair()
# Wide-pair fixture for transport probes: an explicit spec input,
# not a code default (defaults are the model pair above).
FIXTURE_FA, FIXTURE_FB = 190.0, 194.0

_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None,
                             reason="ffmpeg required for v360 probes")

# Exact default-spec serving graphs (pre-yaw spelling at the model pair).
_PLAIN = (f"[0:v]v360=input=fisheye:output=e:ih_fov={MODEL_FA:g}"
          f":iv_fov={MODEL_FA:g}:w=2048:h=1024,format=yuv444p[c];"
          f"[1:v]v360=input=fisheye:output=e:ih_fov={MODEL_FB:g}"
          f":iv_fov={MODEL_FB:g}:yaw=180:w=2048:h=1024,format=yuv444p[d];"
          "[2:v]format=gbrp[e];[c][d][e]maskedmerge,format=yuv444p[s]")
_TONE = (f"[0:v]v360=input=fisheye:output=e:ih_fov={MODEL_FA:g}"
         f":iv_fov={MODEL_FA:g}:w=2048:h=1024,format=gbrp[c0];"
         "[3:v]format=gbrp[tAp];[c0][tAp]blend=all_mode=addition[c1];"
         "[4:v]format=gbrp[tAn];[c1][tAn]blend=all_mode=subtract[c];"
         f"[1:v]v360=input=fisheye:output=e:ih_fov={MODEL_FB:g}"
         f":iv_fov={MODEL_FB:g}:yaw=180:w=2048:h=1024,format=gbrp[d0];"
         "[5:v]format=gbrp[tBp];[d0][tBp]blend=all_mode=addition[d1];"
         "[6:v]format=gbrp[tBn];[d1][tBn]blend=all_mode=subtract[d];"
         "[2:v]format=gbrp[e];[c][d][e]maskedmerge,format=yuv444p[s]")


def _isolate_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(stitch_mod, "cache_dir", lambda: tmp_path)


def _fg(spec, monkeypatch, tmp_path, tone=None):
    seen = {}

    def fake_mask(*a, **kw):
        seen.update(kw)
        return tmp_path / "mask.png"

    monkeypatch.setattr(stitch_mod, "mask_path", fake_mask)
    fg, _ = stitch_mod.sphere_filtergraph(spec, (1.0, 1.0, 1.0), tone=tone)
    return fg, seen


def test_default_yaw_is_zero_and_no_fitted_constant():
    spec = StitchSpec()
    assert spec.yaw_b_deg == 0.0
    # Fitted yaw/roll are per-body registry data, never code constants
    # or serial gates.
    assert not hasattr(stitch_mod, "YAW_B_DEG")
    assert not hasattr(stitch_mod, "YAW_B_SERIAL")
    assert not hasattr(stitch_mod, "ROLL_B_SERIAL")


def test_serving_graph_bit_identical_at_default(tmp_path, monkeypatch):
    _isolate_cache(tmp_path, monkeypatch)
    fg, seen = _fg(StitchSpec(), monkeypatch, tmp_path)
    assert fg == _PLAIN
    assert seen.get("yaw_b_deg", 0.0) == 0.0
    tone = tuple(tmp_path / f"t{i}.png" for i in range(4))
    fg_t, _ = _fg(StitchSpec(), monkeypatch, tmp_path, tone=tone)
    assert fg_t == _TONE
    assert "rorder=" not in fg and "rorder=" not in fg_t


def test_serving_graph_yaw_term_both_variants(tmp_path, monkeypatch):
    _isolate_cache(tmp_path, monkeypatch)
    spec = StitchSpec(yaw_b_deg=0.575)
    fg, seen = _fg(spec, monkeypatch, tmp_path)
    assert fg == _PLAIN.replace(":yaw=180:", ":yaw=-179.425:", 1)
    assert seen.get("yaw_b_deg") == 0.575
    tone = tuple(tmp_path / f"t{i}.png" for i in range(4))
    fg_t, _ = _fg(spec, monkeypatch, tmp_path, tone=tone)
    assert fg_t == _TONE.replace(":yaw=180:", ":yaw=-179.425:", 1)
    # Lens A carries no yaw term (its v360 has no yaw= at all), and
    # rorder stays unset everywhere (default ypr is required).
    assert fg.count("yaw=") == 1 and fg_t.count("yaw=") == 1
    assert "rorder=" not in fg and "rorder=" not in fg_t
    # Roll coexists after the wrapped yaw value.
    fg_r, _ = _fg(StitchSpec(yaw_b_deg=0.575, roll_b_deg=1.34),
                  monkeypatch, tmp_path)
    assert ":yaw=-179.425:roll=1.34:" in fg_r
    # Negative fits wrap the other way.
    fg_n, _ = _fg(StitchSpec(yaw_b_deg=-1.0), monkeypatch, tmp_path)
    assert ":yaw=179:" in fg_n


def test_yaw_helpers_wrap_and_zero_spelling():
    assert stitch_mod._yaw_b_param(0.0) == 180.0
    assert stitch_mod._yaw_b_param(0.575) == pytest.approx(-179.425)
    assert stitch_mod._yaw_b_param(-0.575) == pytest.approx(179.425)
    assert stitch_mod._yaw_b_param(360.0) == pytest.approx(-180.0)
    assert stitch_mod._yaw_token(0.0) == ""
    assert stitch_mod._yaw_token(0.575) == "_yaw0.575"
    assert stitch_mod._yaw_token(-1.0) == "_yaw-1"


def test_analytic_zero_yaw_unchanged():
    sx0, sy0, v0 = lens_to_sphere(197.5, size=720, w=1024, h=512,
                                  back=True)
    sx1, sy1, v1 = lens_to_sphere(197.5, size=720, w=1024, h=512,
                                  back=True, yaw_b_deg=0.0,
                                  roll_b_deg=0.0)
    assert np.array_equal(sx0, sx1) and np.array_equal(sy0, sy1)
    assert np.array_equal(v0, v1)
    ma0, mb0, *_ = build_maps(512, 256, 185.6, 197.5)
    ma1, mb1, *_ = build_maps(512, 256, 185.6, 197.5, yaw_b_deg=0.0)
    assert np.array_equal(ma0[0], ma1[0]) and np.array_equal(mb0[0],
                                                             mb1[0])


def test_analytic_yaw_azimuth_shift_equator_and_both_seams():
    # Rigid azimuth rotation: every B lens pixel's sphere x drops by
    # delta*2048/360 (sign: negative for +delta, the dose slope),
    # sphere y untouched at roll=0 -- at the equator dot and across
    # the full frame (both seam meridians included).
    delta = 0.575
    sx0, sy0, valid = lens_to_sphere(197.5, size=720, w=2048, h=1024,
                                     back=True)
    sx1, sy1, _ = lens_to_sphere(197.5, size=720, w=2048, h=1024,
                                 back=True, yaw_b_deg=delta)
    want = -delta * 2048 / 360
    shift = (sx1.astype(float) - sx0.astype(float) + 1024) % 2048 - 1024
    assert np.abs(shift[valid] - want).max() < 1e-3
    assert np.abs(sy1[valid].astype(float)
                  - sy0[valid].astype(float)).max() < 1e-3
    # Equator dot explicit.
    assert float(shift[360, 540]) == pytest.approx(want, abs=1e-3)
    assert float(sy1[360, 540] - sy0[360, 540]) == pytest.approx(0,
                                                                 abs=1e-3)


def test_analytic_A_maps_bit_identical_at_nonzero_yaw():
    ma0, _, *_ = build_maps(512, 256, 185.6, 197.5)
    ma1, mb1, *_ = build_maps(512, 256, 185.6, 197.5,
                              yaw_b_deg=0.575, roll_b_deg=1.34)
    assert np.array_equal(ma0[0], ma1[0])
    assert np.array_equal(ma0[1], ma1[1])
    # B does move under yaw (the fold is not a no-op in disguise).
    _, mb0, *_ = build_maps(512, 256, 185.6, 197.5)
    assert not np.array_equal(mb0[0], mb1[0])
    # lens_to_sphere front (back=False) also ignores yaw_b_deg.
    sx0, sy0, _ = lens_to_sphere(185.6, size=720, w=1024, h=512,
                                 back=False)
    sx1, sy1, _ = lens_to_sphere(185.6, size=720, w=1024, h=512,
                                 back=False, yaw_b_deg=0.575)
    assert np.array_equal(sx0, sx1) and np.array_equal(sy0, sy1)


def test_analytic_roundtrip_with_yaw_and_roll():
    for yaw, roll in ((0.575, 0.0), (0.575, 1.34), (-2.0, 1.34)):
        _, mb, _, _, _ = build_maps(1024, 512, 185.6, 197.5,
                                    roll_b_deg=roll, yaw_b_deg=yaw)
        sx, sy, _ = lens_to_sphere(197.5, size=2880, w=1024, h=512,
                                   back=True, roll_b_deg=roll,
                                   yaw_b_deg=yaw)
        for (y, x) in ((256, 256), (256, 768), (100, 300), (400, 700)):
            lx = int(round(float(mb[0][y, x])))
            ly = int(round(float(mb[1][y, x])))
            dx = (float(sx[ly, lx]) - x + 512) % 1024 - 512
            dy = float(sy[ly, lx]) - y
            assert abs(dx) <= 1.0 and abs(dy) <= 1.0, (yaw, roll, y, x,
                                                       dx, dy)


def _dot_frame(tmp_path):
    cv2 = pytest.importorskip("cv2")
    img = np.zeros((720, 720, 3), np.uint8)
    cv2.circle(img, (360, 360), 10, (255, 255, 255), -1)
    cv2.circle(img, (540, 360), 10, (255, 255, 255), -1)
    p = tmp_path / "b.png"
    cv2.imwrite(str(p), img)
    black = tmp_path / "a.png"
    cv2.imwrite(str(black), np.zeros((720, 720, 3), np.uint8))
    return black, p


def _blob_centroids(img):
    cv2 = pytest.importorskip("cv2")
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(
        (g > 100).astype(np.uint8), 8)
    w = img.shape[1]
    out = []
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < 20:
            continue
        yy, xx = np.nonzero(lab == i)
        ang = xx / w * 2 * np.pi
        cx = float(np.degrees(np.arctan2(np.sin(ang).mean(),
                                         np.cos(ang).mean())) % 360) / 360 * w
        out.append((cx, float(yy.mean())))
    return sorted(out)


def _analytic_O(x, y, yaw, roll=0.0, w=2048, h=1024):
    sx, sy, _ = lens_to_sphere(FIXTURE_FB, size=720, w=w, h=h, back=True,
                               roll_b_deg=roll, yaw_b_deg=yaw)
    return (float(sx[y, x]) + w / 2) % w, float(sy[y, x])


@_ffmpeg
def test_stills_equirect_dot_probe_yaw(tmp_path, monkeypatch):
    """lens_equirects B chain: the off-axis dot shifts -delta in x
    (analytic yaw fold, broadcast to 2048) and stays on the equator."""
    _isolate_cache(tmp_path, monkeypatch)
    black, bimg = _dot_frame(tmp_path)
    syn = tmp_path / "syn.mkv"
    subprocess.run(["ffmpeg", "-hide_banner", "-v", "error", "-y",
                    "-i", str(black), "-i", str(bimg),
                    "-map", "0:v", "-map", "1:v", "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", "-frames:v", "1", str(syn)],
                   check=True)
    import tempfile
    xs = {}
    for yaw in (0.0, 0.575):
        spec = StitchSpec(yaw_b_deg=yaw, deflare_scale=(0.0, 0.0),
                          lens_fov_a=FIXTURE_FA, lens_fov_b=FIXTURE_FB)
        with tempfile.TemporaryDirectory() as td:
            _, eb = stitch_mod.lens_equirects(
                str(syn), spec, (1.0, 1.0, 1.0), 0.0, td,
                sphere_size=(2048, 1024))
        blobs = _blob_centroids(eb.astype(np.uint8))
        cand = [b for b in blobs if 50 < b[0] < 1000]
        assert len(cand) == 1, (yaw, blobs)
        xs[yaw] = cand[0][0]
        ax, ay = _analytic_O(540, 360, yaw)
        assert abs(cand[0][0] - ax) <= 1.5, (yaw, blobs, ax)
        assert abs(cand[0][1] - ay) <= 1.5, (yaw, blobs, ay)
    assert abs((xs[0.575] - xs[0.0])
               - (-0.575 * 2048 / 360)) <= 1.0


@_ffmpeg
def test_serving_filtergraph_dot_probe_yaw_roll(tmp_path, monkeypatch):
    """Actual sphere_filtergraph B chain at fitted yaw+roll: off-axis
    dot lands at the analytic (yaw-then-roll) position."""
    _isolate_cache(tmp_path, monkeypatch)
    black, bimg = _dot_frame(tmp_path)
    spec = StitchSpec(yaw_b_deg=0.575, roll_b_deg=1.34,
                      deflare_scale=(0.0, 0.0),
                      lens_fov_a=FIXTURE_FA, lens_fov_b=FIXTURE_FB)
    fg, mask = stitch_mod.sphere_filtergraph(
        spec, (1.0, 1.0, 1.0), sphere_size=(2048, 1024))
    assert "rorder=" not in fg
    out = tmp_path / "fg.png"
    subprocess.run(["ffmpeg", "-hide_banner", "-v", "error", "-y",
                    "-loop", "1", "-i", str(black),
                    "-loop", "1", "-i", str(bimg),
                    "-loop", "1", "-i", str(mask),
                    "-filter_complex", fg, "-map", "[s]",
                    "-frames:v", "1", str(out)], check=True)
    cv2 = pytest.importorskip("cv2")
    blobs = _blob_centroids(cv2.imread(str(out)))
    cand = [b for b in blobs if 50 < b[0] < 1000]
    assert len(cand) == 1, blobs
    ax, ay = _analytic_O(540, 360, 0.575, roll=1.34)
    assert abs(cand[0][0] - ax) <= 1.5, (blobs, ax)
    assert abs(cand[0][1] - ay) <= 1.5, (blobs, ay)


def test_cache_keys_yaw_token_and_zero_spelling(tmp_path, monkeypatch):
    _isolate_cache(tmp_path, monkeypatch)
    m0 = stitch_mod.mask_path(FIXTURE_FA, 4.0, 256, 128, FIXTURE_FB)
    assert m0.name == f"mask_v2_F{FIXTURE_FA:g}-{FIXTURE_FB:g}_R4_256x128_rim92.png"
    m1 = stitch_mod.mask_path(FIXTURE_FA, 4.0, 256, 128, FIXTURE_FB,
                              yaw_b_deg=0.575)
    assert m1.name == (f"mask_v2_F{FIXTURE_FA:g}-{FIXTURE_FB:g}_R4_256x128_rim92"
                       "_yaw0.575.png")
    delta = np.zeros((64, 128, 3), np.float32)
    p0, _ = stitch_mod.sphere_delta_to_lens(
        StitchSpec(), delta, size=180)
    p1, _ = stitch_mod.sphere_delta_to_lens(
        StitchSpec(yaw_b_deg=0.575), delta, size=180)
    assert p0.name == f"flow_pos_{MODEL_FB:g}_delta_oframe2_128x64_180.png"
    assert p1.name == (f"flow_pos_{MODEL_FB:g}_delta_oframe2_128x64_180"
                       "_yaw0.575.png")
    pp0, _, cert0 = stitch_mod.leveling_frames(
        StitchSpec(), {512: [6.0, 0.0, 0.0]}, size=180)
    pp1, _, cert1 = stitch_mod.leveling_frames(
        StitchSpec(yaw_b_deg=0.575), {512: [6.0, 0.0, 0.0]}, size=180)
    assert "_yaw" not in pp0.name and "_yaw0.575" in pp1.name
    assert cert0["yaw_b_deg"] == 0.0 and cert1["yaw_b_deg"] == 0.575
    src = tmp_path / "clip.insv"
    src.write_bytes(b"x" * 64)
    k0 = stitch_mod._probe_cache_key(str(src), StitchSpec(), (1, 1, 1),
                                     0.0, (1024, 512), 92)
    k1 = stitch_mod._probe_cache_key(
        str(src), StitchSpec(yaw_b_deg=0.575), (1, 1, 1), 0.0,
        (1024, 512), 92)
    assert k0 is not None and k0 != k1


@_ffmpeg
def test_stills_filename_yaw_token(tmp_path, monkeypatch):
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
    assert d0.name == f"still_syn_t0_F{MODEL_FA:g}-{MODEL_FB:g}_R4_Smeridian.png"
    d1 = stitch_mod.sphere_still(
        str(syn), StitchSpec(yaw_b_deg=0.575, deflare_scale=(0.0, 0.0)),
        0.0, gain=(1.0, 1.0, 1.0), sphere_size=(512, 256))
    assert d1.name == (f"still_syn_t0_F{MODEL_FA:g}-{MODEL_FB:g}_yaw0.575"
                       "_R4_Smeridian.png")


def test_reframe_stitch_record_yaw_field(tmp_path, monkeypatch):
    from steadycut.ingest.cameras.insta360_x4 import PROFILE as X4
    from steadycut.render.reframe import ControlPoint, render

    monkeypatch.setattr(stitch_mod, "cache_dir", lambda: tmp_path)
    monkeypatch.setattr(stitch_mod, "mask_path",
                        lambda *a, **kw: tmp_path / "mask.png")
    render("dummy.insv", "out.mp4", [ControlPoint(t=0.0, fov=100.0)],
           geometry=X4.lens,
           stitch=StitchSpec(method="blend", gain=(1.0, 1.0, 1.0),
                             yaw_b_deg=0.575), dry_run=True)
    assert render.stitch_record["yaw_b_deg"] == 0.575
    render("dummy.insv", "out.mp4", [ControlPoint(t=0.0, fov=100.0)],
           geometry=X4.lens,
           stitch=StitchSpec(method="blend", gain=(1.0, 1.0, 1.0)),
           dry_run=True)
    assert render.stitch_record["yaw_b_deg"] == 0.0


def _impulse_delta(x0, y0=512, amp=200.0, sig=3.0):
    yy, xx = np.mgrid[0:1024, 0:2048].astype(np.float64)
    d = np.exp(-(((xx - x0) ** 2 + (yy - y0) ** 2) / (2 * sig ** 2))) * amp
    return np.repeat(d[:, :, None], 3, axis=2).astype(np.float32)


def _served_centroid(lens_path, spec, tmp_path, tag):
    out = tmp_path / f"eq_{tag}.png"
    yaw = stitch_mod._yaw_b_param(spec.yaw_b_deg)
    roll = stitch_mod._roll_suffix(spec.roll_b_deg)
    subprocess.run(
        ["ffmpeg", "-hide_banner", "-v", "error", "-y", "-i",
         str(lens_path), "-vf",
         f"v360=input=fisheye:output=e:ih_fov={spec.lens_fov_b:g}"
         f":iv_fov={spec.lens_fov_b:g}:yaw={yaw:g}{roll}"
         f":w=2048:h=1024", "-frames:v", "1", str(out)], check=True)
    cv2 = pytest.importorskip("cv2")
    img = cv2.imread(str(out))
    assert img is not None and img.max() > 0, "served frame is empty"
    g = img.astype(np.float64).sum(axis=2)
    w = 2048
    ang = np.arange(w) / w * 2 * np.pi
    cx = float(np.degrees(np.arctan2(
        float((g * np.sin(ang)).sum()), float((g * np.cos(ang)).sum()))
        ) % 360) / 360 * w
    cy = float((g * np.arange(g.shape[0])[:, None]).sum() / g.sum())
    return cx, cy


@_ffmpeg
@pytest.mark.parametrize("seam", [512, 1536])
def test_impulse_lands_own_seam_with_yaw(seam, tmp_path, monkeypatch):
    """Impulse through the ACTUAL sphere_delta_to_lens transport at
    fitted yaw+roll, then the yawed serving reprojection: lands on
    its own seam within 1 px. Without the analytic yaw fold it lands
    ~3.3 px off in x."""
    _isolate_cache(tmp_path, monkeypatch)
    spec = StitchSpec(yaw_b_deg=0.575, roll_b_deg=1.34,
                      lens_fov_a=FIXTURE_FA, lens_fov_b=FIXTURE_FB)
    pp, _ = stitch_mod.sphere_delta_to_lens(spec, _impulse_delta(seam))
    cx, cy = _served_centroid(pp, spec, tmp_path, f"d{seam}")
    dx = float((cx - seam + 1024) % 2048 - 1024)
    assert abs(dx) <= 1.0, (seam, cx)
    assert abs(cy - 512) <= 1.0, (seam, cy)
