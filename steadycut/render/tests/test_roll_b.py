"""Pins for the fitted B-lens clocking (roll_b_deg).

Sign convention is ffmpeg v360's at yaw=180, measured by dot probe:
roll=+phi rotates lens-B content about B's optical axis (centre dot
fixed). The analytic fold in sphere_maps applies the same rotation
(R_z(+phi) on the (dx, dy) ray components in lens_to_sphere coords;
counter-rotation in build_maps), so lens-space transports land where
the rolled serving projection puts them.

Hermetic: synthetic dots/tracks only, no camera media. Cache dirs are
isolated per test.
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

# Exact default-spec serving graphs (pre-roll HEAD spelling). roll_b_deg
# defaults to 0.0 and must emit no roll term at all.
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
    """sphere_filtergraph with the mask build stubbed out (string pins
    do not need a rendered mask); records the mask_path kwargs."""
    seen = {}

    def fake_mask(*a, **kw):
        seen.update(kw)
        return tmp_path / "mask.png"

    monkeypatch.setattr(stitch_mod, "mask_path", fake_mask)
    fg, _ = stitch_mod.sphere_filtergraph(spec, (1.0, 1.0, 1.0), tone=tone)
    return fg, seen


def test_default_roll_is_zero():
    spec = StitchSpec()
    assert spec.roll_b_deg == 0.0
    # A fitted roll is per-body registry data, never a code constant:
    # an unconfigured spec must stay on the uncorrected path.
    assert not hasattr(stitch_mod, "ROLL_B_DEG")


def test_serving_graph_bit_identical_at_default(tmp_path, monkeypatch):
    _isolate_cache(tmp_path, monkeypatch)
    fg, seen = _fg(StitchSpec(), monkeypatch, tmp_path)
    assert fg == _PLAIN
    assert seen.get("roll_b_deg", 0.0) == 0.0
    tone = tuple(tmp_path / f"t{i}.png" for i in range(4))
    fg_t, _ = _fg(StitchSpec(), monkeypatch, tmp_path, tone=tone)
    assert fg_t == _TONE


def test_serving_graph_roll_term_both_variants(tmp_path, monkeypatch):
    _isolate_cache(tmp_path, monkeypatch)
    spec = StitchSpec(roll_b_deg=1.34)
    fg, seen = _fg(spec, monkeypatch, tmp_path)
    assert fg == _PLAIN.replace(":yaw=180:", ":yaw=180:roll=1.34:", 1)
    assert seen.get("roll_b_deg") == 1.34
    tone = tuple(tmp_path / f"t{i}.png" for i in range(4))
    fg_t, _ = _fg(spec, monkeypatch, tmp_path, tone=tone)
    assert fg_t == _TONE.replace(":yaw=180:", ":yaw=180:roll=1.34:", 1)
    # Lens A carries no roll in either variant.
    assert fg.count("roll=") == 1 and fg_t.count("roll=") == 1
    # Negative fits spell with their sign.
    fg_n, _ = _fg(StitchSpec(roll_b_deg=-1.34), monkeypatch, tmp_path)
    assert ":yaw=180:roll=-1.34:" in fg_n


def test_roll_helpers_zero_spelling():
    assert stitch_mod._roll_suffix(0.0) == ""
    assert stitch_mod._roll_suffix(1.34) == ":roll=1.34"
    assert stitch_mod._roll_token(0.0) == ""
    assert stitch_mod._roll_token(1.34) == "_roll1.34"


def test_analytic_zero_pins_unchanged():
    # Values captured at pre-roll HEAD; the fold must not move roll=0.
    sx, sy, valid = lens_to_sphere(197.5, size=720, w=1024, h=512,
                                   back=True)
    assert float(sx[360, 540]) == pytest.approx(652.4445, abs=1e-3)
    assert float(sy[180, 360]) == pytest.approx(115.5556, abs=1e-3)
    assert float(sx[600, 650]) == pytest.approx(816.3680, abs=1e-3)
    _ma, mb, *_ = build_maps(1024, 512, 195.9, 197.5)
    assert float(mb[0][256, 256]) == pytest.approx(127.5949, abs=1e-3)
    assert float(mb[1][100, 300]) == pytest.approx(460.7034, abs=1e-3)


def test_analytic_roundtrip_with_roll():
    # build_maps (inverse) and lens_to_sphere (forward) must agree at
    # nonzero roll: a sphere pixel's B lens coords project back onto
    # the same sphere pixel within 1 px.
    for roll in (1.34, -2.0):
        _, mb, _, _, _ = build_maps(1024, 512, 195.9, 197.5,
                                    roll_b_deg=roll)
        sx, sy, _ = lens_to_sphere(197.5, size=2880, w=1024, h=512,
                                   back=True, roll_b_deg=roll)
        for (y, x) in ((256, 256), (256, 768), (100, 300), (400, 700)):
            lx = int(round(float(mb[0][y, x])))
            ly = int(round(float(mb[1][y, x])))
            dx = (float(sx[ly, lx]) - x + 512) % 1024 - 512
            dy = float(sy[ly, lx]) - y
            assert abs(dx) <= 1.0 and abs(dy) <= 1.0, (roll, y, x, dx, dy)


def _dot_frame(tmp_path):
    """720px lens-B frame: centre dot + right dot (incidence ~49 deg)."""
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
    """Circular-x blob centroids (dots near x=0 wrap-split in two)."""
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


def _right_dot_y(blobs):
    # The right dot lands mid-frame (x~140/1024); the centre dot wraps
    # x=0. Pick the blob away from the wrap.
    cand = [b for b in blobs if 50 < b[0] < 500]
    assert len(cand) == 1, blobs
    return cand[0][1]


def _analytic_O(x, y, roll, w=1024, h=512):
    sx, sy, _ = lens_to_sphere(FIXTURE_FB, size=720, w=w, h=h, back=True,
                               roll_b_deg=roll)
    return (float(sx[y, x]) + w / 2) % w, float(sy[y, x])


@_ffmpeg
def test_stills_equirect_dot_probe(tmp_path, monkeypatch):
    """lens_equirects B chain: centre dot fixed under roll, off-axis
    dot moves to the analytic rolled position (within 1.5 px)."""
    _isolate_cache(tmp_path, monkeypatch)
    black, bimg = _dot_frame(tmp_path)
    syn = tmp_path / "syn.mkv"
    subprocess.run(["ffmpeg", "-hide_banner", "-v", "error", "-y",
                    "-i", str(black), "-i", str(bimg),
                    "-map", "0:v", "-map", "1:v", "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", "-frames:v", "1", str(syn)],
                   check=True)
    import tempfile
    for roll in (0.0, 1.34):
        spec = StitchSpec(roll_b_deg=roll, deflare_scale=(0.0, 0.0),
                          lens_fov_a=FIXTURE_FA, lens_fov_b=FIXTURE_FB)
        with tempfile.TemporaryDirectory() as td:
            _, eb = stitch_mod.lens_equirects(
                str(syn), spec, (1.0, 1.0, 1.0), 0.0, td,
                sphere_size=(1024, 512))
        blobs = _blob_centroids(eb.astype(np.uint8))
        _, ay = _analytic_O(540, 360, roll)
        assert abs(_right_dot_y(blobs) - ay) <= 1.5, (roll, blobs, ay)
        # Centre dot stays on the equator under roll.
        cy = min(blobs, key=lambda b: min(b[0], 1024 - b[0]))[1]
        assert abs(cy - 256) <= 2.0, (roll, blobs)


@_ffmpeg
def test_serving_filtergraph_dot_probe(tmp_path, monkeypatch):
    """Actual sphere_filtergraph B chain (v360 + mask merge): same
    centre-fixed / off-axis-moved behaviour as the stills chain."""
    _isolate_cache(tmp_path, monkeypatch)
    black, bimg = _dot_frame(tmp_path)
    for roll in (0.0, 1.34):
        spec = StitchSpec(roll_b_deg=roll, deflare_scale=(0.0, 0.0),
                          lens_fov_a=FIXTURE_FA, lens_fov_b=FIXTURE_FB)
        fg, mask = stitch_mod.sphere_filtergraph(
            spec, (1.0, 1.0, 1.0), sphere_size=(1024, 512))
        out = tmp_path / f"fg_{roll}.png"
        subprocess.run(["ffmpeg", "-hide_banner", "-v", "error", "-y",
                        "-loop", "1", "-i", str(black),
                        "-loop", "1", "-i", str(bimg),
                        "-loop", "1", "-i", str(mask),
                        "-filter_complex", fg, "-map", "[s]",
                        "-frames:v", "1", str(out)], check=True)
        cv2 = pytest.importorskip("cv2")
        blobs = _blob_centroids(cv2.imread(str(out)))
        _, ay = _analytic_O(540, 360, roll)
        assert abs(_right_dot_y(blobs) - ay) <= 1.5, (roll, blobs, ay)


def test_cache_keys_roll_token_and_zero_spelling(tmp_path, monkeypatch):
    _isolate_cache(tmp_path, monkeypatch)
    # Mask: exact pre-roll spelling at 0; token appended when nonzero.
    m0 = stitch_mod.mask_path(FIXTURE_FA, 4.0, 256, 128, FIXTURE_FB)
    assert m0.name == f"mask_v2_F{FIXTURE_FA:g}-{FIXTURE_FB:g}_R4_256x128_rim92.png"
    m1 = stitch_mod.mask_path(FIXTURE_FA, 4.0, 256, 128, FIXTURE_FB,
                              roll_b_deg=1.34)
    assert m1.name == (f"mask_v2_F{FIXTURE_FA:g}-{FIXTURE_FB:g}_R4_256x128_rim92"
                       "_roll1.34.png")
    # Delta transport keys.
    delta = np.zeros((64, 128, 3), np.float32)
    p0, _ = stitch_mod.sphere_delta_to_lens(
        StitchSpec(), delta, size=180)
    p1, _ = stitch_mod.sphere_delta_to_lens(
        StitchSpec(roll_b_deg=1.34), delta, size=180)
    assert p0.name == f"flow_pos_{MODEL_FB:g}_delta_oframe2_128x64_180.png"
    assert p1.name == (f"flow_pos_{MODEL_FB:g}_delta_oframe2_128x64_180"
                       "_roll1.34.png")
    # Leveling keys + cert.
    pp0, _, cert0 = stitch_mod.leveling_frames(
        StitchSpec(), {512: [6.0, 0.0, 0.0]}, size=180)
    pp1, _, cert1 = stitch_mod.leveling_frames(
        StitchSpec(roll_b_deg=1.34), {512: [6.0, 0.0, 0.0]}, size=180)
    assert "_roll" not in pp0.name and "_roll1.34" in pp1.name
    assert cert0["roll_b_deg"] == 0.0 and cert1["roll_b_deg"] == 1.34
    # Probe cache identity separates rolls.
    src = tmp_path / "clip.insv"
    src.write_bytes(b"x" * 64)
    k0 = stitch_mod._probe_cache_key(str(src), StitchSpec(), (1, 1, 1),
                                     0.0, (1024, 512), 92)
    k1 = stitch_mod._probe_cache_key(
        str(src), StitchSpec(roll_b_deg=1.34), (1, 1, 1), 0.0,
        (1024, 512), 92)
    assert k0 is not None and k0 != k1


@_ffmpeg
def test_stills_filename_roll_token(tmp_path, monkeypatch):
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
        str(syn), StitchSpec(roll_b_deg=1.34, deflare_scale=(0.0, 0.0)),
        0.0, gain=(1.0, 1.0, 1.0), sphere_size=(512, 256))
    assert d1.name == (f"still_syn_t0_F{MODEL_FA:g}-{MODEL_FB:g}_roll1.34"
                       "_R4_Smeridian.png")


def _impulse_delta(x0, y0=512, amp=200.0, sig=3.0):
    yy, xx = np.mgrid[0:1024, 0:2048].astype(np.float64)
    d = np.exp(-(((xx - x0) ** 2 + (yy - y0) ** 2) / (2 * sig ** 2))) * amp
    return np.repeat(d[:, :, None], 3, axis=2).astype(np.float32)


def _served_centroid(lens_path, spec, tmp_path, tag, rows=None):
    """Reproject a lens-B frame through the serving v360 spelling for
    this spec (yaw=180 plus roll when set); circular-x centroid and
    plain-y centroid, optionally over a row band."""
    cv2 = pytest.importorskip("cv2")
    out = tmp_path / f"eq_{tag}.png"
    fov = f"{spec.lens_fov_b:g}"
    roll = stitch_mod._roll_suffix(spec.roll_b_deg)
    subprocess.run(
        ["ffmpeg", "-hide_banner", "-v", "error", "-y", "-i",
         str(lens_path), "-vf",
         f"v360=input=fisheye:output=e:ih_fov={fov}:iv_fov={fov}"
         f":yaw=180{roll}:w=2048:h=1024",
         "-frames:v", "1", str(out)], check=True)
    img = cv2.imread(str(out))
    assert img is not None and img.max() > 0, "served frame is empty"
    g = img.astype(np.float64).sum(axis=2)
    if rows is not None:
        g = g[rows]
    w = 2048
    ang = np.arange(w) / w * 2 * np.pi
    cx = float(np.degrees(np.arctan2(
        float((g * np.sin(ang)).sum()), float((g * np.cos(ang)).sum()))
        ) % 360) / 360 * w
    y0 = 0 if rows is None else rows.start
    cy = float((g * np.arange(g.shape[0])[:, None]).sum() / g.sum()) + y0
    return cx, cy


def _wrap_diff(x, ref, w=2048):
    return float((x - ref + w / 2) % w - w / 2)


@_ffmpeg
@pytest.mark.parametrize("seam", [512, 1536])
def test_impulse_lands_own_seam_with_roll(seam, tmp_path, monkeypatch):
    """Impulse through the ACTUAL transports with roll_b=1.34, then the
    rolled serving reprojection: lands on its own seam within 1 px
    (x and y). The y pin is the roll-sensitive one: with the analytic
    fold omitted the same impulse delivers ~7 px off in y. Leveling
    is pinned in the equator corridor band (full-height centroids are
    skewed by pole-row validity, not by seam landing)."""
    _isolate_cache(tmp_path, monkeypatch)
    spec = StitchSpec(roll_b_deg=1.34, lens_fov_a=FIXTURE_FA,
                      lens_fov_b=FIXTURE_FB)
    pp, _ = stitch_mod.sphere_delta_to_lens(spec, _impulse_delta(seam))
    cx, cy = _served_centroid(pp, spec, tmp_path, f"d{seam}")
    assert abs(_wrap_diff(cx, seam)) <= 1.0, (seam, cx)
    assert abs(cy - 512) <= 1.0, (seam, cy)
    lp, _, cert = stitch_mod.leveling_frames(spec, {seam: [6.0, 6.0, 6.0]})
    assert cert["applied"] is True and cert["roll_b_deg"] == 1.34
    cx, _ = _served_centroid(lp, spec, tmp_path, f"l{seam}",
                             rows=slice(462, 563))
    assert abs(_wrap_diff(cx, seam)) <= 1.0, (seam, cx)
    # The fold reaches leveling: its lens-space frame differs from the
    # unrolled spec's at the same step.
    lp0, _, _ = stitch_mod.leveling_frames(StitchSpec(),
                                           {seam: [6.0, 6.0, 6.0]})
    cv2 = pytest.importorskip("cv2")
    a = cv2.imread(str(lp)).astype(float)
    b = cv2.imread(str(lp0)).astype(float)
    assert np.abs(a - b).max() > 0
