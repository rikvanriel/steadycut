"""Pins for near-field repair: displace, repair, auto (synthetic)."""
import numpy as np


def _shifted(h=256, w=2048, dx=40, seed=11):
    rng = np.random.default_rng(seed)
    A = (rng.random((h, w, 3)) * 255).astype(np.uint8)
    B = np.zeros_like(A)
    B[:, dx:] = A[:, :w - dx]  # B-side double: same content dx right
    return A, B


def test_span_displacement_recovers_shift():
    from steadycut.render.nearfield import span_displacement
    A, B = _shifted()
    dx, n = span_displacement(A, B, (60, 200, 1500, 1620))
    assert dx is not None and abs(dx - 40) <= 4, (dx, n)


def test_span_displacement_refuses_bland():
    from steadycut.render.nearfield import span_displacement
    A = np.full((256, 2048, 3), 180, np.uint8)
    dx, n = span_displacement(A, A.copy(), (60, 200, 1500, 1620))
    assert dx is None


def test_repair_spans_collapses_double():
    from steadycut.render.nearfield import repair_spans
    A, B = _shifted()
    h, w = A.shape[:2]
    wgt = np.zeros((h, w), np.float32)
    wgt[:, 1536:] = 1.0  # hard cut at the seam: B shown right
    span = ((100, 160, 1460, 1545), 40.0, 1536)
    M = repair_spans(A, B, wgt, [span], reroute=False, multiband=False)
    ref = A[100:160, 1460:1545].astype(float)
    got = M[100:160, 1460:1545].astype(float)
    assert np.abs(got - ref).mean() < 12.0


def test_auto_repair_clean_pair_is_plain_merge():
    from steadycut.render.nearfield import auto_repair
    A, B = _shifted(dx=0)
    h, w = A.shape[:2]
    wgt = np.zeros((h, w), np.float32)
    wgt[:, 1536:] = 1.0
    M, cert = auto_repair(A, B, wgt)
    assert cert["spans"] == []
    # passthrough: caller keeps its own (multiband) img.
    assert M is None


def _local_double(dx=60, seed=13):
    """Copied bar on independent backgrounds (zero-offset never matches,
    the displaced copy matches exactly -- the washed-snow regime)."""
    rng = np.random.default_rng(seed)
    A = (rng.random((256, 2048, 3)) * 255).astype(np.uint8)
    B = (rng.random((256, 2048, 3)) * 255).astype(np.uint8)
    B[100:160, 1514:1594] = A[100:160, 1470:1550]
    return A, B


def test_auto_repair_fires_on_shifted_pair():
    # T1 freeze LIFTED by the measured-FOV fit: the 44px paste is a
    # true double, and the budget admits it. Asserts repair fires.
    from steadycut.render.nearfield import auto_repair
    A, B = _local_double()
    h, w = A.shape[:2]
    wgt = np.zeros((h, w), np.float32)
    wgt[:, 1536:] = 1.0
    # Explicit wide-pair fixture: the span sits in a wide joint.
    M, cert = auto_repair(A, B, wgt, fov_a=190.0, fov_b=194.0)
    assert M is not None
    assert cert["spans"], "detection must still fire"
    assert all(s["action"] == "warp+trim+patch" for s in cert["spans"]), \
        cert["spans"]



def test_reroute_flag_runs_and_keeps_single():
    from steadycut.render.nearfield import repair_spans
    A, B = _shifted(dx=40)
    h, w = A.shape[:2]
    wgt = np.zeros((h, w), np.float32)
    wgt[:, 1536:] = 1.0
    span = ((100, 160, 1460, 1545), 40.0, 1536)
    M = repair_spans(A, B, wgt, [span], reroute=True, multiband=True)
    plain = (A.astype(float) * (1 - wgt[:, :, None])
             + B.astype(float) * wgt[:, :, None])
    zone = (slice(100, 160), slice(1500, 1600))
    assert (np.abs(M[zone].astype(float) - A[zone].astype(float)).mean()
            < np.abs(plain[zone].astype(float) - A[zone].astype(float)
                     ).mean())


def test_multiband_merge_rescues_both_zero_partition():
    # Both eroded masks zero over a non-black source that lens A
    # analytically covers: the partition sums to zero, so a plain
    # multiband merge renders jet black there. The rescue must show
    # the analytic source instead (exact: the feather is saturated
    # where the partition sum is zero).
    from steadycut.render.nearfield import multiband_merge
    h, w = 64, 96
    A = np.full((h, w, 3), (30, 160, 90), np.uint8)  # BGR, non-black
    Bc = np.full((h, w, 3), (200, 40, 40), np.uint8)
    wgt = np.full((h, w), 0.25)
    dead = np.zeros((h, w), bool)
    out = multiband_merge(
        A, Bc, wgt, dead, dead,
        analyticA=np.ones((h, w), bool), analyticB=dead)
    assert np.array_equal(out, A[:out.shape[0], :out.shape[1]])


def test_multiband_merge_both_zero_stays_black_without_analytic_cover():
    # The gate: pixels no lens analytically covers are true exterior
    # (black fill) -- the rescue must not resurrect them.
    from steadycut.render.nearfield import multiband_merge
    h, w = 64, 96
    A = np.full((h, w, 3), (30, 160, 90), np.uint8)
    Bc = np.full((h, w, 3), (200, 40, 40), np.uint8)
    wgt = np.full((h, w), 0.25)
    dead = np.zeros((h, w), bool)
    out = multiband_merge(
        A, Bc, wgt, dead, dead, analyticA=dead, analyticB=dead)
    assert not out.any()


def test_multiband_merge_rescue_confined_where_partition_honest():
    # Confinement pin: with both partition masks valid everywhere the
    # blurred partition sum is 255 everywhere (>= 128), so the rescue
    # feather is zero everywhere and analytic cover must not leak
    # outside the rescue zone: all-ones analytic renders byte-identical
    # to all-zeros analytic. (This guards a property the rescue
    # already has; it fails only if the zone widens past the honest
    # blend.)
    from steadycut.render.nearfield import multiband_merge
    rng = np.random.default_rng(7)
    h, w = 64, 96
    A = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
    Bc = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
    wgt = np.tile(np.linspace(0.0, 1.0, w), (h, 1))
    alive = np.ones((h, w), bool)
    dead = np.zeros((h, w), bool)
    plain = multiband_merge(
        A, Bc, wgt, alive, alive, analyticA=dead, analyticB=dead)
    rescued = multiband_merge(
        A, Bc, wgt, alive, alive, analyticA=alive, analyticB=alive)
    assert np.array_equal(rescued, plain)


def test_multiband_merge_both_zero_both_analytic_weighted_fallback():
    # Both masks zero and both lenses analytic: no single lens wins,
    # so the rescue shows the (1-w)A + wB weighted fallback. Exact
    # (0 DN tolerance): the feather is saturated at partition sum
    # zero, and the channel values keep the w=0.25 fallback integral
    # so uint8 truncation cannot blur the pin.
    from steadycut.render.nearfield import multiband_merge
    h, w = 64, 96
    A = np.full((h, w, 3), (32, 160, 88), np.uint8)  # BGR
    Bc = np.full((h, w, 3), (200, 40, 44), np.uint8)
    wgt = np.full((h, w), 0.25)
    dead = np.zeros((h, w), bool)
    alive = np.ones((h, w), bool)
    out = multiband_merge(
        A, Bc, wgt, dead, dead, analyticA=alive, analyticB=alive)
    expect = np.full((h, w, 3), (74, 130, 77), np.uint8)
    assert np.array_equal(out, expect[:out.shape[0], :out.shape[1]])
