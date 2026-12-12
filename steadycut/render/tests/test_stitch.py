"""Pins for the blend stitch: cached artifacts, sane gains, wired graph."""
from pathlib import Path

import numpy as np
import pytest

from steadycut.ingest.footage import footage_root
from steadycut.ingest.cameras.insta360_x4 import PROFILE as X4
from steadycut.render.stitch import (GAIN_DEFAULT, StitchSpec, cache_dir,
                                     deflare_frame, mask_path)


def test_mask_is_cached_and_sized_with_a_ramp():
    import cv2
    m1 = mask_path(182.2, 4.0)
    m2 = mask_path(182.2, 4.0)
    assert m1 == m2 and m1.exists()
    assert "v2" in m1.name  # analytic mask, not the retired geq bytes
    img = cv2.imread(str(m1), 0)
    assert img.shape == (1024, 2048)
    # ramp, not a step: mid values exist between the plateaus
    assert 0 < int((img == 128).sum()) + int(((img > 10) & (img < 245)).sum())
    # Graph polarity pin: 255 at sphere front (x=0, where the yaw-180 B
    # track's center sits), 0 at x=1024 (A's center). maskedmerge white
    # selects the second input — flip either half and the blend inverts.
    assert img[512, 0] == 255 and img[512, 1024] == 0


def test_routed_mask_path_differs_and_caches():
    import cv2
    import numpy as np
    poly = {512: np.full(1024, 516.0), 1536: np.full(1024, 1536.0)}
    m1 = mask_path(185.0, 4.0, fov_b=183.5, polylines=poly)
    m2 = mask_path(185.0, 4.0, fov_b=183.5, polylines=poly)
    assert m1 == m2 and "_r" in m1.name  # routed key differs from meridian
    base = mask_path(185.0, 4.0, fov_b=183.5)
    assert m1 != base
    a = cv2.imread(str(m1), 0).astype(float)
    b = cv2.imread(str(base), 0).astype(float)
    diff = np.abs(a - b)
    assert diff.max() > 30  # 4 px shift on a ~22 px ramp moves values ~46
    assert (diff > 0).mean() < 0.05  # ...but stays local to the corridor


def test_deflare_field_is_zero_at_center_and_grows_to_rim():
    import cv2
    p = deflare_frame(182.2, (5.39, -7.2, 9.36, -0.85))
    img = cv2.imread(str(p)).astype(np.float32)
    assert img[1440, 1440, 0] == 0.0
    rim = img[1440, 100, 0]
    assert 4.0 < rim < 12.0
    assert (img[:, :, 1:] == 0).all()


def test_gain_default_is_near_unity_and_bounded():
    assert all(0.9 < g < 1.1 for g in GAIN_DEFAULT)


def test_stitch_spec_defaults_are_model_geometry():
    """Geometry defaults are the model nominal pair; the METHOD default is
    blend (the working seam), legacy explicit-only. A legacy-for-cost default measures
    ~80x off the real bake wall."""
    s = StitchSpec()
    assert (s.lens_fov_a, s.lens_fov_b, s.ramp_deg) == (*X4.lens.fov_pair(), 4.0)
    assert s.method == "blend"
    assert StitchSpec(method="legacy").method == "legacy"
    assert s.gain is None  # measured per clip, never carried


# --- delivered pixels: the default path must not ship the blue seam line ---

_SEAM_SRC = Path(f"{footage_root()}/"
                 "VID_20260519_074911_00_010_011-Original/"
                 "VID_20260519_074911_00_010.insv")
_needs_footage = pytest.mark.skipif(not _SEAM_SRC.exists(),
                                    reason="source footage not present")


def _seam_blue_spike(video) -> float:
    """Blue-excess (B-G, BGR) spike at the frame-center seam column.

    The view is centred on a sphere seam (yaw=90), so the seam sits at
    the middle column. Legacy draws the rim-blue line there (~+15 DN
    over both plateaus on the bench footage); blend deflares it away
    (centre follows the plateaus). Spike = centre 5 columns minus the
    bluer plateau (40-80 px out on the nearer side).
    """
    import cv2
    cap = cv2.VideoCapture(str(video))
    ok, fr = False, None
    for _ in range(16):
        ok, fr = cap.read()
    cap.release()
    assert ok and fr is not None, f"no frames decoded from {video}"
    f = fr.astype(float)
    blue = (f[:, :, 0] - f[:, :, 1]).mean(axis=0)
    cx = f.shape[1] // 2
    centre = blue[cx - 2:cx + 3].mean()
    plateau = max(blue[cx - 80:cx - 40].mean(), blue[cx + 40:cx + 80].mean())
    return float(centre - plateau)


@_needs_footage
def test_default_render_has_no_blue_seam_line(tmp_path):
    """stitch=None (the API/harness default) must render blend pixels.

    Under a legacy default the centre-seam blue spike
    reads ~+15 DN there vs <=0 under blend. The explicit-legacy
    control proves the metric can see the line at all.
    """
    from steadycut.render.reframe import ControlPoint, render
    view = [ControlPoint(t=0.0, fov=100.0, pitch=0.0, yaw=90.0)]
    default_out = tmp_path / "default.mp4"
    render(str(_SEAM_SRC), default_out, view, start=10.0, duration=1.0,
           size=(640, 480), preset="ultrafast")  # stitch=None = trap
    legacy_out = tmp_path / "legacy.mp4"
    render(str(_SEAM_SRC), legacy_out, view, start=10.0, duration=1.0,
           size=(640, 480), preset="ultrafast",
           stitch=StitchSpec(method="legacy"))
    legacy_spike = _seam_blue_spike(legacy_out)
    assert legacy_spike > 10.0, (
        f"control blind: legacy seam spike {legacy_spike:.1f} DN, "
        "metric does not see the blue line")
    default_spike = _seam_blue_spike(default_out)
    assert default_spike < 5.0, (
        f"default render ships the legacy blue seam line "
        f"(spike {default_spike:.1f} DN vs legacy {legacy_spike:.1f})")
