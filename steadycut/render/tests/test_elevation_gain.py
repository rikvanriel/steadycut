"""elevation_gain: per-lens elevation level fit on the overlap.

The substrate (measured on real footage): the overlap B-minus-A
difference varies with sphere elevation (-7.2 DN top sky, -3.2 low
sky, -1.7 ground at the t553.5 instant), so the scalar measure_gain
cannot express it. The stage fits that profile per elevation
tertile on flat both-valid overlap pixels near the seam candidates
and applies the neutral gain to lens B. These pins use synthetic
elevation-binned fixtures: the fitted correction must reproduce
the fixture D per bin by construction, a constant-D fixture must
correct uniformly, and missing overlap/flat pixels must fail open
(no correction) -- the pre-stage code fails every pin here (no
elevation stage exists there).
"""
import numpy as np

from steadycut.render.nearfield import (elevation_gain, edge_flatten,
                                        residual_level)


def _wgt(h=300, w=800, seam=200, half=20):
    x = np.arange(w, dtype=float)
    return np.repeat(np.clip((x - (seam - half)) / (2 * half),
                             0, 1)[None, :], h, axis=0)


def _pair(dns, levels=(180.0, 180.0, 180.0), h=300, w=800):
    """A flat per tertile at levels[k]; B = A + dns[k] per tertile."""
    A = np.empty((h, w, 3), np.float32)
    B = np.empty((h, w, 3), np.float32)
    for k in range(3):
        y0, y1 = k * h // 3, (k + 1) * h // 3
        A[y0:y1] = levels[k]
        B[y0:y1] = levels[k] + dns[k]
    return A, B, _wgt(h, w)


def _centre(h, k):
    # rows around tertile k's centre (gain anchors exactly there)
    c = (k * h // 3 + (k + 1) * h // 3 - 1) // 2
    return slice(c - 5, c + 6)


def test_elevation_profile_reproduces_per_bin():
    A, B, wgt = _pair((-12.0, -6.0, -1.5))
    A2, B2, info = elevation_gain(A.copy(), B.copy(), wgt)
    # lens A is never modified
    assert np.array_equal(A2, A)
    assert info["elev_applied"]
    h = A.shape[0]
    for k, dn in enumerate((-12.0, -6.0, -1.5)):
        sl = _centre(h, k)
        resid = float(np.median(B2[sl] - A[sl]))
        corr = float(np.median(B[sl] - B2[sl]))
        # fitted correction reproduces the measured D at the bin
        # centre (B-B2 == dn there), and closes B-A there
        assert abs(corr - dn) < 1.0, (k, corr, dn)
        assert abs(resid) < 1.0, (k, resid)
    # ground bin correction is small by construction (fixture D -1.5)
    sl = _centre(h, 2)
    assert abs(float(np.median(B[sl] - B2[sl]))) <= 2.0


def test_constant_dn_uniform_correction():
    # constant D at different levels per bin: one uniform DN
    # correction, not a per-bin dose that follows level
    A, B, wgt = _pair((6.0, 6.0, 6.0), levels=(150.0, 180.0, 210.0))
    _, B2, info = elevation_gain(A.copy(), B.copy(), wgt)
    h = A.shape[0]
    corrs = [float(np.median(B[_centre(h, k)] - B2[_centre(h, k)]))
             for k in range(3)]
    for c in corrs:
        assert abs(c - 6.0) < 1.0, corrs
    assert max(corrs) - min(corrs) < 1.5, corrs
    assert info["elev_applied"]


def test_no_overlap_fails_open():
    A, B, wgt = _pair((-12.0, -6.0, -1.5))
    vB = np.zeros(A.shape[:2], bool)
    A2, B2, info = elevation_gain(A.copy(), B.copy(), wgt,
                                  validA=np.ones(A.shape[:2], bool),
                                  validB=vB)
    assert np.array_equal(B2, B)
    assert np.array_equal(A2, A)
    assert not info["elev_applied"]
    assert info["elev_gain"] == [1.0, 1.0, 1.0]


def test_no_flat_pixels_fails_open():
    # 1-px checkerboard: local variance refuses every pixel
    h, w = 300, 800
    yy, xx = np.mgrid[0:h, 0:w]
    A = np.where((xx + yy) % 2, 230.0, 40.0).astype(np.float32)
    A = np.broadcast_to(A[:, :, None], (h, w, 3)).copy()
    B = A + 8.0
    _, B2, info = elevation_gain(A.copy(), B.copy(), _wgt(h, w))
    assert np.array_equal(B2, B)
    assert not info["elev_applied"]


def test_measured_at_second_seam_only():
    # both-valid only near the second seam candidate: the pooled
    # per-candidate measurement still fits (the gain is per lens,
    # not per seam) and corrects B at the bin centres
    h, w = 300, 800
    A = np.full((h, w, 3), 180.0, np.float32)
    B = A.copy()
    B[:100] -= 12.0
    B[100:200] -= 6.0
    B[200:] -= 1.5
    x = np.arange(w, dtype=float)
    wgt = np.where((x > 200) & (x < 600), 0.0, 1.0)
    r1 = np.clip((x - 180) / 40, 0, 1)
    wgt = np.where((x >= 180) & (x <= 220), 1 - r1, wgt)
    r2 = np.clip((x - 580) / 40, 0, 1)
    wgt = np.where((x >= 580) & (x <= 620), r2, wgt)
    wgt = np.repeat(wgt[None, :], h, axis=0)
    band = np.abs(x - 600) <= 30
    v = np.repeat(band[None, :], h, axis=0)
    _, B2, info = elevation_gain(A.copy(), B.copy(), wgt,
                                 validA=v, validB=v)
    assert info["elev_applied"]
    for k, dn in enumerate((-12.0, -6.0, -1.5)):
        sl = _centre(h, k)
        corr = float(np.median(B[sl] - B2[sl]))
        assert abs(corr - dn) < 1.0, (k, corr, dn)


def test_saturated_b_pixel_clips_not_wraps_after_chain():
    # regression (Opus review of the first Leg2 commit): the gain
    # rides B over its whole frame, so a saturated 252 patch in the
    # top tertile under a 1.0345 gain reached 260.7 float and the
    # stills chain's unclipped astype(np.uint8) wrapped it to 4 --
    # sun/blown snow on B turned black. elevation_gain must clip;
    # the patch sits far from the seam so the later stages' feathers
    # leave it untouched (the cast below mirrors the pre-fix stills
    # cast, which is exactly where the wrap happened).
    A, B, wgt = _pair((-6.0, -6.0, -6.0))
    A[20:60, 600:700] = 252.0
    B[20:60, 600:700] = 252.0
    ea, eb, info = elevation_gain(A.copy(), B.copy(), wgt)
    assert info["elev_applied"]
    assert float(eb.max()) <= 255.0
    assert float(np.median(eb[40, 650])) == 255.0
    ea, eb, _ = edge_flatten(ea, eb, wgt)
    ea, eb, _ = residual_level(ea, eb, wgt)
    patch = eb[20:60, 600:700].astype(np.uint8)
    assert int(patch.min()) >= 250


def test_saturated_pairs_excluded_from_fit():
    # saturated overlap pairs (252 = 252) carry no ratio information
    # and, passing the bright floor, pull the median gain to 1.0.
    # Top tertile here is majority saturated over a minority of
    # unsaturated 200/188 pixels: with the upper brightness cap the
    # fit follows the unsaturated pixels (correction > 4 DN on
    # their rows); without it the median ratio is 1.0 and nothing
    # applies.
    h, w = 300, 800
    A = np.full((h, w, 3), 180.0, np.float32)
    B = A.copy()
    A[:60] = 252.0
    B[:60] = 252.0
    A[80:100] = 200.0
    B[80:100] = 188.0
    _, B2, info = elevation_gain(A.copy(), B.copy(), _wgt(h, w))
    assert info["elev_applied"]
    corr = float(np.median(B[88:100] - B2[88:100]))
    assert corr < -4.0, corr
