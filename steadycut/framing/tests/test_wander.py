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
    WANDER_SIGMA_FRAC, Constraints, WanderConstraints, WanderResult,
    _wander_gradient, _wander_objective, _yaw_pitch_dirs, bell_potential,
    occupancy_against_implied, solve, solve_wander,
    solve_wander_from_samples, wander_fractions, wander_metrics,
    wander_objective,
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


def test_jump80_converged_hard_keeps_subject_in_frame():
    """An 80-degree subject jump at the DEFAULT iteration budget.

    Converged behaviour, not an iteration-budget artefact: the
    hard projection keeps the subject in frame, the achieved slew
    sits at the soft limit (an earlier version of this test pinned
    slew 29.16 deg/s at 400 iterations, which fell to ~10.5 at
    4000 -- the unconverged solve, re-teaching itself as a test),
    and quadrupling the budget barely moves slew/u/objective.
    Cross-check quadrupling through `wander_objective`, the same
    function the solver's best-iterate selection uses.

    NON-CAUSAL PRE-PAN, stated for the eye check: this solve is
    offline over the whole segment, so the aim pans ~40 degrees
    BEFORE the jump at t=10 and the subject already sits at
    u ~ 0.15 at t=9.9 (left of centre, anticipating the jump).
    Whether that anticipation reads as intentional reframing or
    as the camera leaving too early is the owner's eye judgment;
    it is inherent to solving the whole path at once, not a bug
    in the jump handling.
    """
    t = np.arange(201) / 10.0
    sy = np.where(t < 10, 0.0, 80.0)
    c = WanderConstraints(times=t, subject_yaw_deg=sy,
                          subject_pitch_deg=np.zeros(len(t)),
                          accepted=np.ones(len(t), bool))
    r = solve_wander(c)
    assert r.u_frac.max() <= 0.95 + 1e-9 and r.u_frac.min() >= 0.05 - 1e-9
    assert r.report["hard_frame_violations"] == 0
    assert r.report["hard_margin_violations"] == 0
    # Converged slew: at (not far past) the soft limit, not the
    # 29 deg/s an unconverged budget produced.
    assert r.report["max_slew_deg_s"] <= 1.5 * r.report["slew_limit_deg_s"]
    # Budget stability: 4x iterations change behaviour only slightly.
    c4 = WanderConstraints(times=t, subject_yaw_deg=sy,
                           subject_pitch_deg=np.zeros(len(t)),
                           accepted=np.ones(len(t), bool), iters=4 * c.iters)
    r4 = solve_wander(c4)
    assert abs(r4.report["max_slew_deg_s"]
               - r.report["max_slew_deg_s"]) \
        <= 0.2 * r.report["max_slew_deg_s"]
    assert abs(r4.u_frac.max() - r.u_frac.max()) <= 0.05
    obj, obj4 = wander_objective(c, r.aim_yaw_deg, r.aim_pitch_deg), \
        wander_objective(c4, r4.aim_yaw_deg, r4.aim_pitch_deg)
    assert obj <= 1.5 * obj4
    # Ends inside the flat BAND, not merely inside the hard margin
    # (the earlier commit message claimed this without asserting it).
    assert 0.25 <= r.u_frac[-1] <= 0.75
    # The pre-pan, asserted so the eye check can see it is real:
    # at t=9.9 (index 99) the aim has already moved most of the way.
    assert r.aim_yaw_deg[99] > 20.0
    assert r.u_frac[99] < 0.35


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


def test_bridged_samples_join_segments_lost_breaks_and_report_honestly():
    """Stack (R2): real `bridge_lost_spans` output fed through
    `solve_wander_from_samples`. A bridged run joins the segments
    into one (aim exists across it) but is reported as bridged, not
    measured lock; the same run left lost breaks the segments (aim
    NaN across it) and reports lost. Before the bridged flag was
    threaded through wander, bridged samples counted as accepted
    lock with no separate count/span -- this test fails on that."""
    from steadycut.framing.subject_tracker import (
        TrackSample, bridge_lost_spans)

    n = 61
    sy = np.linspace(0.0, 12.0, n)
    samples = []
    for i in range(n):
        lost = 30 <= i <= 40
        samples.append(TrackSample(
            i / 10.0, -999.0 if lost else float(sy[i]), 0.0,
            0.0 if lost else 0.9, lost))
    lost_run = solve_wander_from_samples(samples)
    assert [len(s) for s in lost_run.segments()] == [30, 20]
    assert np.isnan(lost_run.aim_yaw_deg[30:41]).all()
    assert lost_run.report["bridged"] == 0
    assert lost_run.report["measured"] == 50
    assert lost_run.report["bridged_spans"] == []
    assert lost_run.report["lost_spans"] == [(3.0, 4.0)]
    assert not lost_run.bridged.any()

    bridged_samples = bridge_lost_spans(samples, max_gap_s=2.0)
    assert [x.bridged for x in bridged_samples[30:41]] == [True] * 11
    r = solve_wander_from_samples(bridged_samples)
    # Bridged joins: one segment, finite aim across the former gap.
    assert [len(s) for s in r.segments()] == [61]
    assert np.isfinite(r.aim_yaw_deg).all()
    # Honest reporting: accepted includes bridged, measured excludes it.
    assert r.report["samples"] == 61
    assert r.report["accepted"] == 61
    assert r.report["measured"] == 50
    assert r.report["bridged"] == 11
    assert r.report["bridged_spans"] == [(3.0, 4.0)]
    assert r.report["lost"] == 0
    assert r.report["lost_spans"] == []
    assert r.bridged[30:41].all()
    assert not r.bridged[:30].any() and not r.bridged[41:].any()


def test_coasted_samples_join_segments_lost_breaks_and_report_honestly():
    """Stack (R2): coasted samples (predicted dirs through a
    meridian-straddle coast episode, `TrackSample(coasted=True)`)
    fed through `solve_wander_from_samples`. A coasted run joins
    the segments into one (aim exists across it) but is reported as
    coasted, not measured lock; the same run left lost breaks the
    segments. Coasted+lost and bridged+coasted inputs refuse. Before
    the coasted flag was threaded through wander, coasted samples
    counted as accepted lock with no separate count/span -- this
    test fails on that."""
    from steadycut.framing.subject_tracker import TrackSample

    n = 61
    sy = np.linspace(0.0, 12.0, n)

    def make(flags):
        out = []
        for i in range(n):
            kind = flags[i]
            out.append(TrackSample(
                i / 10.0, float(sy[i]), 0.0,
                0.25 if kind == "coasted" else 0.0 if kind == "lost" else 0.9,
                kind == "lost", coasted=(kind == "coasted")))
        return out

    kinds = ["measured"] * n
    for i in range(30, 41):
        kinds[i] = "coasted"
    r = solve_wander_from_samples(make(kinds))
    assert [len(x) for x in r.segments()] == [61]
    assert np.isfinite(r.aim_yaw_deg).all()
    assert r.report["samples"] == 61
    assert r.report["accepted"] == 61
    assert r.report["measured"] == 50
    assert r.report["bridged"] == 0
    assert r.report["coasted"] == 11
    assert r.report["coasted_spans"] == [(3.0, 4.0)]
    assert r.report["lost"] == 0
    assert r.report["lost_spans"] == []
    assert r.coasted[30:41].all()
    assert not r.coasted[:30].any() and not r.coasted[41:].any()

    kinds_lost = ["measured"] * n
    for i in range(30, 41):
        kinds_lost[i] = "lost"
    r2 = solve_wander_from_samples(make(kinds_lost))
    assert [len(x) for x in r2.segments()] == [30, 20]
    assert np.isnan(r2.aim_yaw_deg[30:41]).all()
    assert r2.report["coasted"] == 0
    assert r2.report["coasted_spans"] == []
    assert r2.report["measured"] == 50
    assert not r2.coasted.any()

    # Contradictory flags refuse before any solve. TrackSample itself
    # refuses both constructions; the wander layer must also refuse
    # duck-typed equivalents that bypass it.
    class _Duck:
        def __init__(self, t, yaw, lost, bridged=False, coasted=False):
            self.t, self.yaw_deg, self.pitch_deg = t, yaw, 0.0
            self.lost, self.bridged, self.coasted = lost, bridged, coasted

    duck_coast_lost = [_Duck(i / 10.0, float(sy[i]), 30 <= i <= 40,
                             coasted=(30 <= i <= 40)) for i in range(n)]
    with pytest.raises(ValueError, match="coasted"):
        solve_wander_from_samples(duck_coast_lost)
    duck_both = [_Duck(i / 10.0, float(sy[i]), False,
                       bridged=(30 <= i <= 40),
                       coasted=(35 <= i <= 40)) for i in range(n)]
    with pytest.raises(ValueError, match="bridged and coasted"):
        solve_wander_from_samples(duck_both)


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


def _feasible_hold_then_follow(sy):
    """Hand-built feasible aim (pitch 0): hold, then follow far
    enough to keep the subject at the flat-band edge (u=0.75)."""
    edge = float(_yaw_for_u(0.75))
    aim = np.empty(len(sy))
    aim[0] = sy[0]
    for i in range(1, len(sy)):
        aim[i] = aim[i - 1]
        if sy[i] - aim[i] > edge:
            aim[i] = sy[i] - edge
        elif sy[i] - aim[i] < -edge:
            aim[i] = sy[i] + edge
    return aim


@pytest.mark.parametrize("dur", [40.0, 60.0])
def test_long_traverse_converges(dur):
    """Steady 3 deg/s for 40 s / 60 s -- a per-sample objective pins
    u at the hard bound (100 samples at 0.95 on the 40 s case,
    objective ~100x a feasible hold-then-follow path) and flips the
    aim ~265 degrees on the last sample of the 60 s case.  The
    solve must stay in frame, never wrap/flip, and score no worse
    than the feasible path constructed here."""
    hz = 10.0
    t = np.arange(0, dur + 1e-9, 1.0 / hz)
    sy = 3.0 * t
    c = WanderConstraints(times=t, subject_yaw_deg=sy,
                          subject_pitch_deg=np.zeros(len(t)),
                          accepted=np.ones(len(t), bool))
    r = solve_wander(c)
    feasible = _feasible_hold_then_follow(sy)
    obj = wander_objective(c, r.aim_yaw_deg, r.aim_pitch_deg)
    obj_feas = wander_objective(c, feasible, np.zeros(len(t)))
    assert obj <= obj_feas * (1.0 + 1e-9) + 1e-12, (obj, obj_feas)
    # Below the hard margin everywhere, with nothing pinned there.
    assert r.u_frac.max() <= 0.95 and r.u_frac.min() >= 0.05
    assert r.u_frac.max() < 0.90
    assert r.report["hard_frame_violations"] == 0
    assert r.report["hard_margin_violations"] == 0
    # No wrap/flip: per-sample aim steps stay at traverse scale and
    # the aim ends following at the band edge (subject - edge).
    assert np.abs(np.diff(r.aim_yaw_deg)).max() < 1.0
    edge = float(_yaw_for_u(0.75))
    assert abs(r.aim_yaw_deg[-1] - (sy[-1] - edge)) < 5.0


@pytest.mark.parametrize("speed,dur", [(15.0, 60.0), (20.0, 30.0)])
def test_fast_traverse_above_slew_converges(speed, dur):
    """Steady traverses FASTER than the soft slew limit (10 deg/s)
    -- the class the 3 deg/s tests above cannot guard, because
    there the cap pass never bites and objective<=feasible holds
    by construction.  On e26ca571 both cases flipped the aim
    ~264 degrees in one 0.1 s step (objective 691 vs a feasible
    1.32 at 15 deg/s/60 s; 1378 vs 4.93 at 20 deg/s/30 s): the
    slew-cap sweeps accumulated aim lag at (speed - slew)*dt per
    step and the hard re-projection ran only between whole
    rounds, so past ~180 degrees of lag the shortest rotation
    landed on the wrong side.  The solve must stay in frame,
    score no worse than the feasible band-edge path, and step
    at traverse scale (speed*dt per sample), never flip-scale."""
    hz = 10.0
    t = np.arange(0, dur + 1e-9, 1.0 / hz)
    sy = speed * t
    c = WanderConstraints(times=t, subject_yaw_deg=sy,
                          subject_pitch_deg=np.zeros(len(t)),
                          accepted=np.ones(len(t), bool))
    r = solve_wander(c)
    feasible = _feasible_hold_then_follow(sy)
    obj = wander_objective(c, r.aim_yaw_deg, r.aim_pitch_deg)
    obj_feas = wander_objective(c, feasible, np.zeros(len(t)))
    assert obj <= obj_feas * (1.0 + 1e-9) + 1e-12, (obj, obj_feas)
    assert r.u_frac.max() <= 0.95 + 1e-9 and r.u_frac.min() >= 0.05 - 1e-9
    assert r.report["hard_frame_violations"] == 0
    assert r.report["hard_margin_violations"] == 0
    # No flip: steps stay at traverse scale, and the aim ends on
    # the subject's trailing side, in front of it.
    assert np.abs(np.diff(r.aim_yaw_deg)).max() <= 2.0 * speed / hz
    assert 0.0 < sy[-1] - r.aim_yaw_deg[-1] < 90.0


def test_sample_rate_independence_ramp():
    """The same 60-degree ramp over 20 s at 5 Hz and 30 Hz: the
    objective is time-weighted, so the parked fraction and aim end
    agree (a per-sample mean gave u_end 0.759 vs 0.857)."""
    ends = []
    for hz in (5.0, 30.0):
        t = np.arange(0, 20 + 1e-9, 1.0 / hz)
        r = _wander(np.linspace(0, 60, len(t)), t=t)
        ends.append((r.u_frac[-1], r.aim_yaw_deg[-1]))
        assert r.report["hard_frame_violations"] == 0
    assert abs(ends[0][0] - ends[1][0]) < 0.05, ends
    assert abs(ends[0][1] - ends[1][1]) < 3.0, ends


def test_margin_counter_tolerates_samples_on_the_bound():
    """Samples the projection placed exactly on the bound
    (u == 1 - margin, plus float noise) are not violations; a real
    excursion past the bound still counts, down to 1e-6 of frame
    width (the counter's 1e-9 tolerance must not mask one)."""
    n = 5
    res = WanderResult(
        times=np.arange(n) / 10.0, aim_yaw_deg=np.zeros(n),
        aim_pitch_deg=np.zeros(n), subject_yaw_deg=np.zeros(n),
        subject_pitch_deg=np.zeros(n), accepted=np.ones(n, bool),
        segment_id=np.zeros(n, dtype=int),
        u_frac=np.array([0.95, 0.05, 0.95 + 1e-6, 0.05 - 1e-6, 0.951]),
        v_frac=np.full(n, 0.5),
        h_fov_deg=100.0, aspect_w_h=4.0 / 3.0, slew_deg_s=10.0,
        hard_margin_frac=0.05)
    assert wander_metrics(res)["hard_margin_violations"] == 3


def test_gradient_matches_objective_finite_difference():
    """The adjoint gradient is the gradient of the time-weighted
    objective, on irregular sampling too (locks the per-second
    weighting and the acceleration adjoint)."""
    t = np.cumsum(np.array([0.0, 0.13, 0.07, 0.21, 0.09, 0.17, 0.05,
                            0.11, 0.19, 0.08, 0.14, 0.10]))
    n = len(t)
    sy = 3.0 * t + 4.0 * np.sin(t)
    sp = 2.0 * np.cos(2 * t)
    c = WanderConstraints(times=t, subject_yaw_deg=sy,
                          subject_pitch_deg=sp,
                          accepted=np.ones(n, bool))
    rng = np.random.default_rng(3)
    yaw, pitch = rng.normal(0, 4, n), rng.normal(0, 4, n)
    s_dirs = _yaw_pitch_dirs(sy, sp)
    gY, gP = _wander_gradient(t, s_dirs, yaw, pitch, c)
    h = 1e-4
    for arr, grad, is_yaw in ((yaw, gY, True), (pitch, gP, False)):
        for i in range(n):
            up, dn = arr.copy(), arr.copy()
            up[i] += h
            dn[i] -= h
            def f(a, is_yaw=is_yaw):
                return _wander_objective(
                    t, s_dirs, a if is_yaw else yaw,
                    pitch if is_yaw else a, c)
            assert grad[i] == pytest.approx(
                (f(up) - f(dn)) / (2 * h), abs=1e-6)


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


def test_wander_direction_inputs_are_tracker_world_under_mounts():
    """Mount probe: wander inputs carry no mount-frame leak.

    There is no mount input anywhere on this path: `body_attitudes`
    integrates the CAMERA gyro into tracker WORLD quaternions
    (WORLD = camera BODY at the first IMU sample), the tracker
    converts crop BODY rays to WORLD directions through those same
    quaternions, and wander consumes those WORLD yaw/pitch pairs
    (subject and aim alike) -- fractions only ever see two
    directions in one common frame. The absolute-GT fixture below
    plants joint rider motion (pan, excursion pitch, lean) and a
    moving subject/aim in GT world, mounts the camera by a fixed
    rotation M about body up (0/+90/-90/180, plus a pitch-axis
    spot check), and feeds the camera-frame gyro through the real
    `body_attitudes`: the production conversion must recover the
    GT tracker-world subject directions (expected from the GT
    matrices alone) at every mount, and the wander fractions of
    a fixed physical subject/aim pair must be unchanged under
    mounts about body up.

    The falsifier is the one-sided rotation: gyro rotated into
    the rider frame before `body_attitudes` while subject BODY
    rays stay camera-frame (the double-apply mismatch). It must
    miss by tens of degrees, while rotating BOTH sides recovers
    exactly -- a mount rotation may enter this path on both sides
    or neither, never on one. Fraction invariance is claimed only
    for mounts about body up: tracker WORLD is camera BODY at the
    first sample, so a pitch or roll mount tilts the roll-0 basis
    the fractions are expressed in, much as the rider's initial
    pitch already does at mount 0. Subject and aim share that one
    tilted frame, so the resulting fraction shift is a property
    of the tracker-up convention, not a mount leak; the x90 check
    below therefore asserts direction recovery only. Fractions
    are tracker-frame direction fractions (roll-0 basis about
    tracker up, the convention `apply_absolute_aim` aims in); the
    delivered-pixel mapping of those fractions is pinned
    separately by `test_fractions_match_rectilinear_pixel`.
    """
    from scipy.spatial.transform import Rotation as Rot
    from steadycut.framing.subject_coords import (
        body_attitudes, body_dir_to_world_dir, dir_to_yaw_pitch,
        sample_attitude, yaw_pitch_to_dir)
    from steadycut.stabilization import orientation as _O
    from steadycut.testing import synthetic_motion as _mot
    from steadycut.testing.synthetic_profile import AXIS
    hz, dur = 200.0, 6.0
    t = np.arange(int(dur * hz)) / hz

    def _axis(axis, deg):
        v = np.zeros((len(t), 3))
        v[:, axis] = np.radians(deg)
        return _O.from_rotvec(v)

    q_gt = _O._mul(_O._mul(
        _axis(1, 25.0 * np.sin(2 * np.pi * 0.15 * t)),
        _axis(0, -45.0 + 20.0 * np.sin(2 * np.pi * 0.30 * t))),
        _axis(2, 30.0 * np.sin(2 * np.pi * 0.40 * t)))
    r_rider = Rot.from_quat(q_gt[:, [1, 2, 3, 0]]).as_matrix()
    w_rider = _mot.body_rates(q_gt, 1.0 / hz)
    idx = np.arange(100, len(t) - 100, 50)
    ts = t[idx]
    subj_w = yaw_pitch_to_dir(30.0 + 15.0 * np.sin(2 * np.pi * 0.07 * ts),
                              10.0 + 8.0 * np.sin(2 * np.pi * 0.11 * ts + 1.0))
    aim_w = yaw_pitch_to_dir(5.0 + 4.0 * np.sin(2 * np.pi * 0.05 * ts),
                             -5.0 + 3.0 * np.cos(2 * np.pi * 0.09 * ts))

    def _raw(body_rates):
        raw = np.zeros_like(body_rates)
        for comp, (col, sign) in enumerate(
                [(AXIS.pitch[0], AXIS.pitch[1]),
                 (AXIS.yaw[0], AXIS.yaw[1]),
                 (AXIS.roll[0], AXIS.roll[1])]):
            raw[:, col] = sign * body_rates[:, comp]
        return raw

    def _angle(a, b):
        return np.degrees(np.arccos(np.clip(
            np.einsum("ij,ij->i", a, b), -1, 1)))

    def _recover(gyro_rates, body_dirs):
        """Integrate the given gyro rates through `body_attitudes`
        and convert the given BODY rays with those quaternions:
        one wiring, both sides stated by the caller."""
        t_s, q_w = body_attitudes(t, _raw(gyro_rates), AXIS)
        return body_dir_to_world_dir(
            body_dirs, sample_attitude(t_s, q_w, ts))

    fractions = {}
    for label, mount in (
            ("y0", Rot.identity()),
            ("y+90", Rot.from_euler("y", 90.0, degrees=True)),
            ("y-90", Rot.from_euler("y", -90.0, degrees=True)),
            ("y180", Rot.from_euler("y", 180.0, degrees=True)),
            ("x90", Rot.from_euler("x", 90.0, degrees=True))):
        m = mount.as_matrix()                    # v_rider = M v_cam
        r_cam = r_rider @ m
        # GT subject rays in camera BODY at sample times.
        rays = np.einsum("nji,nj->ni", r_cam[idx], subj_w)
        got = _recover(w_rider @ m, rays)     # cam gyro, cam rays
        want = np.einsum("ij,nj->ni", r_cam[0].T, subj_w)
        err = _angle(got, want)
        assert err.max() < 0.01, (
            f"mount {label}: tracker-world subject off GT by "
            f"{err.max():.4f} deg")
        # Fraction invariance is asserted only for mounts about
        # body up (see docstring); x90 pins direction recovery.
        if label == "x90":
            continue
        sy, sp = dir_to_yaw_pitch(got)
        ay, ap = dir_to_yaw_pitch(
            np.einsum("ij,nj->ni", r_cam[0].T, aim_w))
        fractions[label] = wander_fractions(sy, sp, ay, ap, 100.0, 4.0 / 3.0)
    u0, v0 = fractions["y0"]
    for label in ("y+90", "y-90", "y180"):
        u, v = fractions[label]
        assert np.abs(u - u0).max() < 1e-9, label
        assert np.abs(v - v0).max() < 1e-9, label

    # One-sided rotation (double-apply mismatch) must fail loudly:
    # rider-frame gyro with camera-frame rays misses by tens of
    # degrees, while rotating the rays by the same mount recovers.
    m90 = Rot.from_euler("y", 90.0, degrees=True).as_matrix()
    r_cam90 = r_rider @ m90
    rays90 = np.einsum("nji,nj->ni", r_cam90[idx], subj_w)
    want_rider = np.einsum("ij,nj->ni", r_rider[0].T, subj_w)
    bad = _recover(w_rider, rays90)
    bad_err = _angle(bad, want_rider)
    assert np.median(bad_err) > 10.0, (
        f"one-sided mount rotation unexpectedly tracks GT "
        f"(median err {np.median(bad_err):.2f} deg)")
    paired = _recover(w_rider, np.einsum("ij,nj->ni", m90, rays90))
    paired_err = _angle(paired, want_rider)
    assert paired_err.max() < 0.01, (
        f"both-sides mount rotation off GT by {paired_err.max():.4f} deg")
