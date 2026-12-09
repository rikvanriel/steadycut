"""T4 wander controller: bell potential over the path optimiser.

Pitch mode (`solve`) is unchanged (see test_path_optimizer.py); these
tests pin the wander invariant instead: movement is aim VELOCITY,
the aim holds still inside the flat middle band, stay-in-frame is a
hard projection that overrides the soft slew, lost samples break
aim segments, yaw is unwrapped, and a band-edge oscillation faster
than f_lowpass/3 produces no fast aim reversal (R13).

Dogfood note: the whole-array-perturbation directional-derivative
bug this solver first shipped with (aim stayed exactly at the
held init on every symmetric scenario) is kept honest by the
oscillation and slow-wander tests below, which fail on that code.
"""

import numpy as np
import pytest

from steadycut.framing.path_optimizer import (
    WANDER_SIGMA_FRAC, Constraints, WanderConstraints, bell_potential,
    occupancy_against_implied, solve, solve_wander,
    solve_wander_from_samples, wander_fractions, wander_metrics,
)

TAN50 = np.tan(np.radians(50.0))     # h_fov 100 default below


def _yaw_for_u(u):
    """Yaw offset (deg, pitch 0) putting the subject at fraction u
    under a zero aim at h_fov 100: u = 0.5 + 0.5*tan(off)/tan(50)."""
    return np.degrees(np.arctan((2 * np.asarray(u, float) - 1) * TAN50))


def _wander(syaw, spitch=None, acc=None, t=None, **kw):
    syaw = np.asarray(syaw, float)
    n = len(syaw)
    return solve_wander(WanderConstraints(
        times=np.arange(n) / 10.0 if t is None else t,
        subject_yaw_deg=syaw,
        subject_pitch_deg=np.zeros(n) if spitch is None else spitch,
        accepted=np.ones(n, bool) if acc is None else acc, **kw))


def test_bell_potential_flat_top_quadratic_tails():
    # Sigma is a design constant (arch-5), pinned so a future edit
    # cannot quietly re-tune it to a clip.
    assert WANDER_SIGMA_FRAC == pytest.approx(1.0 / 6.0)
    u = np.array([0.1, 0.25, 0.5, 0.75, 0.9, 0.0, 1.0])
    v = bell_potential(u)
    assert v[1] == 0.0 and v[2] == 0.0 and v[3] == 0.0     # flat middle half
    # at the frame edge: ((0.5-0.25)/(1/6))^2 = 2.25; at 0.9: (0.15*6)^2
    assert v[5] == pytest.approx(2.25) and v[6] == pytest.approx(2.25)
    assert v[0] == pytest.approx(v[4]) == pytest.approx(0.81)
    assert bell_potential(0.5 + 0.1) == 0.0                # no pull to centre


def test_fractions_match_rectilinear_pixel():
    """u/v are the delivered-frame rectilinear pixel fractions
    (subject_coords convention at roll 0), not a small-angle guess."""
    from steadycut.framing.subject_coords import (
        body_dir_to_rectilinear_pixel, yaw_pitch_to_dir)
    W, H, hfov = 960, 720, 100.0
    rng = np.random.default_rng(0)
    sy = rng.uniform(-40, 40, 40)
    sp = rng.uniform(-30, 30, 40)
    ay = rng.uniform(-20, 20, 40)
    ap = rng.uniform(-15, 15, 40)
    u, v = wander_fractions(sy, sp, ay, ap, hfov, 4.0 / 3.0)
    for i in range(len(sy)):
        px, py, front = body_dir_to_rectilinear_pixel(
            yaw_pitch_to_dir(sy[i], sp[i]), W, H, hfov, float(ay[i]), float(ap[i]))
        if front:
            assert u[i] == pytest.approx(px / W, abs=1e-12)
            assert v[i] == pytest.approx(py / H, abs=1e-12)


def test_pitch_mode_unchanged_identity():
    base = -19.0 + 3.0 * np.sin(np.linspace(0, 6, 240))
    out = solve(Constraints(base=base, times=np.arange(240) / 4.0, iters=50))
    assert np.allclose(out, base, atol=1e-9)


def test_flat_band_holds_aim_still():
    """Subject roaming inside the middle half: the aim must not chase
    it (no pull exists there by design)."""
    t = np.arange(201) / 10.0
    u = 0.5 + 0.2 * t / 20.0                       # 0.5 -> 0.7, inside band
    r = _wander(_yaw_for_u(u), t=t)
    assert np.ptp(np.asarray(u)) > 0.15            # subject really moved
    assert np.max(np.abs(r.aim_yaw_deg - r.aim_yaw_deg[0])) < 1e-6
    assert np.allclose(r.u_frac[-1], 0.7, atol=0.02)


def test_ramp_lags_at_the_band_edge_not_centred():
    """A subject travelling on: the aim follows only enough to keep
    it near the band edge -- wander, not slavish centring."""
    t = np.arange(201) / 10.0
    r = _wander(np.linspace(0, 60, len(t)), t=t)
    assert np.ptp(r.aim_yaw_deg) < 0.75 * 60.0     # aim moved far less
    assert 0.70 < r.u_frac[-1] < 0.85              # parked near the edge
    assert r.report["hard_frame_violations"] == 0
    assert r.report["occupancy_u"]["outer10_right_fraction"] == 0.0


def test_hard_constraint_overrides_soft_slew():
    """An 80-degree subject jump threatens the frame edge: the hard
    projection keeps the subject in frame even though the aim then
    slews well past the (soft, reported) limit."""
    t = np.arange(201) / 10.0
    sy = np.where(t < 10, 0.0, 80.0)
    r = _wander(sy, t=t)
    assert r.u_frac.max() <= 0.95 + 1e-9 and r.u_frac.min() >= 0.05 - 1e-9
    assert r.report["hard_frame_violations"] == 0
    assert r.report["hard_margin_violations"] == 0
    assert r.report["max_slew_deg_s"] > r.report["slew_limit_deg_s"]


def test_lost_samples_break_segments_no_interpolation():
    from steadycut.framing.subject_tracker import TrackSample
    n = 101
    sy = np.concatenate([np.linspace(0, 10, 40), np.full(21, -999.0),
                         np.linspace(50, 60, 40)])
    acc = np.ones(n, bool)
    acc[40:61] = False
    r = _wander(sy, acc=acc)
    segs = r.segments()
    assert [len(s) for s in segs] == [40, 40]
    assert np.isnan(r.aim_yaw_deg[40:61]).all()
    assert np.isnan(r.u_frac[40:61]).all()
    assert r.report["lost_spans"] == [(4.0, 6.0)]
    assert r.report["lost_pct"] == pytest.approx(100 * 21 / 101)
    # Segment independence (the no-interpolation teeth): solving the
    # first segment alone reproduces its aim; any coupling across
    # the gap would move it.
    r1 = _wander(sy[:40])
    assert np.allclose(r.aim_yaw_deg[:40], r1.aim_yaw_deg, atol=1e-9)
    # T3 sample objects + clip-start shift, the stack-test entry point.
    samples = [TrackSample(i / 10 + 100.0, float(sy[i]), 0.0,
                           0.0 if not acc[i] else 0.9, bool(not acc[i]))
               for i in range(n)]
    r2 = solve_wander_from_samples(samples, start=100.0)
    assert np.allclose(r2.times, r.times)
    assert np.allclose(r2.aim_yaw_deg[:40], r.aim_yaw_deg[:40], atol=1e-9)


def test_seam_crossing_unwrapped_aim():
    sy = np.linspace(170, 230, 121)
    wrapped = np.where(sy > 180, sy - 360, sy)
    r = _wander(wrapped)
    assert r.aim_yaw_deg[0] == pytest.approx(170.0, abs=0.5)
    assert r.aim_yaw_deg[-1] > 180.0               # unwrapped, short way
    assert np.abs(np.diff(r.aim_yaw_deg)).max() < 5.0
    assert r.report["hard_frame_violations"] == 0


def test_r13_band_edge_oscillation_no_fast_reversal():
    """Subject oscillating across both band edges at 1 Hz (the
    correction must stay below f_lowpass/3 = 1/6 Hz at the default
    0.5 Hz): the aim barely moves, slews nowhere near the limit,
    carries no >= f_lowpass/3 component of any size, and never
    reverses fast."""
    t = np.arange(200) / 10.0
    u = 0.5 + 0.3 * np.sin(2 * np.pi * 1.0 * t)    # 0.2..0.8 at 1 Hz
    r = _wander(_yaw_for_u(u), t=t)
    subj_range = np.ptp(_yaw_for_u(u))
    assert np.ptp(r.aim_yaw_deg) < 0.1 * subj_range
    assert r.report["max_slew_deg_s"] < r.report["slew_limit_deg_s"]
    vel = np.diff(r.aim_yaw_deg) / np.diff(t)
    strong = [i for i in range(1, len(vel))
              if np.sign(vel[i]) != np.sign(vel[i - 1])
              and abs(vel[i]) > 1.0 and abs(vel[i - 1]) > 1.0]
    assert strong == []
    a = r.aim_yaw_deg - r.aim_yaw_deg.mean()
    fr = np.fft.rfftfreq(len(a), 0.1)
    amp = np.abs(np.fft.rfft(a * np.hanning(len(a)))) * 2 / len(a)
    assert amp[fr >= 0.5 / 3].max() < 0.25         # deg, nothing fast


def test_slow_wander_is_followed_partially():
    """The same swing at 0.05 Hz (well under f_lowpass/3) IS followed,
    partially: subject roams the middle half, aim creeps after it."""
    t = np.arange(200) / 10.0
    u = 0.5 + 0.35 * np.sin(2 * np.pi * 0.05 * t)
    r = _wander(_yaw_for_u(u), t=t)
    assert np.ptp(_yaw_for_u(u)) > 5.0
    assert np.ptp(r.aim_yaw_deg) > 5.0
    assert np.ptp(r.aim_yaw_deg) < 0.5 * np.ptp(_yaw_for_u(u))
    assert r.u_frac.min() > 0.2 and r.u_frac.max() < 0.8


def test_vertical_weight_smaller_same_form():
    t = np.arange(201) / 10.0
    # 25 degrees: v reaches 0.24 under a held aim -- just outside the
    # flat band, well inside the hard margin, so with weight 0 the
    # aim must not move at all and with the default weight it must.
    sp = np.linspace(0, 25, len(t))
    held = _wander(np.zeros(len(t)), spitch=sp, t=t, vertical_weight=0.0)
    assert np.ptp(held.aim_pitch_deg) < 1e-6       # no vertical pull at all
    # 40 degrees: the same bell at weight 0.5 follows well past the
    # band edge while the subject stays in frame.
    sp40 = np.linspace(0, 40, len(t))
    weighed = _wander(np.zeros(len(t)), spitch=sp40, t=t)   # default 0.5
    assert weighed.aim_pitch_deg[-1] > 2.0         # same bell, smaller weight
    assert weighed.v_frac[-1] < 0.5                # subject rose in frame
    assert weighed.report["hard_frame_violations"] == 0


def test_metrics_against_implied_occupancy():
    """Pre-registered metrics on known fractions: a uniform middle-half
    occupancy has middle fraction 1, zero outer dwell, and its L1
    distance to the implied flat-top-plus-tails target is the
    distance between those two known histograms."""
    from steadycut.framing.path_optimizer import implied_occupancy
    occ = occupancy_against_implied(np.linspace(0.25, 0.75, 1001))
    assert occ["middle_half_fraction"] == 1.0
    assert occ["outer10_left_fraction"] == 0.0
    assert occ["outer10_right_fraction"] == 0.0
    edges, implied = implied_occupancy()
    assert implied.sum() == pytest.approx(1.0)
    # uniform on [0.25, 0.75]: edge bins 2 and 7 are half covered
    # (0.05 of the 0.5 span), bins 3..6 are full.
    expected_hist = np.array([0, 0, .1, .2, .2, .2, .2, .1, 0, 0.0])
    assert occ["l1_vs_implied"] == pytest.approx(
        float(np.sum(np.abs(expected_hist - implied))), abs=0.02)
    # implied is flat-topped, NOT peaked: middle bins nearly equal,
    # and strictly above the edge bins
    assert implied[4] == pytest.approx(implied[5])
    assert implied[5] > implied[0] > 0.0


def test_metrics_report_shape_and_validation():
    r = _wander(_yaw_for_u(np.linspace(0.5, 0.7, 50)))
    m = r.report
    for key in ("lost_pct", "hard_frame_violations", "max_slew_deg_s",
                "occupancy_u", "occupancy_v", "controller_wall_s",
                "controller_wall_ratio"):
        assert key in m
    assert m["hard_frame_violations"] == 0
    assert m["controller_wall_s"] > 0
    with pytest.raises(ValueError):
        _wander([0.0, 1.0], t=np.array([0.0, 0.0]))       # non-increasing t
    with pytest.raises(ValueError):
        _wander([0.0, np.nan])                            # accepted NaN
    empty = _wander([], t=np.array([]))
    assert len(empty.times) == 0 and empty.segments() == []
    assert wander_metrics(empty)["hard_frame_violations"] == 0
