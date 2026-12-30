"""Synthetics for vqf_level.level_shifts (rev2 validation a/b/c).

Fixtures are RAW-sensor terms with the real X4 map (yaw=(1,-1),
pitch=(2,-1), roll=(0,-1)): gravity lives in raw column 1 (reads +g at
rest, as on footage). Identity maps hide the frame logic under test.
(a) rigid +-10 deg oscillation about raw-x: shifts track the tilt
    through the settled formula (corr + amplitude pin the direction).
(b) yawing at 7 deg/s for 20 s with 1 g body-fixed lateral: the rate
    gate fires and holds pre-turn level while the same formula on RAW
    accel (fail-old) sits banked ~45 deg.
(c) static 30 deg tilt about raw-x: shifts sit at the formula value
    (tilt is tilt; head-look is not special).
"""
import numpy as np

from steadycut.stabilization import vqf_level as VL
from steadycut.stabilization.level import shift_from_gravity


class Map:
    yaw = (1, -1)
    pitch = (2, -1)
    roll = (0, -1)


def test_rigid_roll_tracks():
    dt, n = 0.01, 2000
    t = np.arange(n) * dt
    th = np.radians(10.0 * np.sin(2 * np.pi * 0.05 * t))
    thd = np.radians(10.0 * 2 * np.pi * 0.05 * np.cos(2 * np.pi * 0.05 * t))
    g = 9.81
    gyro = np.column_stack([np.degrees(thd), np.zeros(n), np.zeros(n)])
    accel = np.column_stack([np.zeros(n), g * np.cos(th), g * np.sin(th)])
    s, _ps, _ = VL.level_shifts(t, gyro, accel, Map())
    thd_deg = np.degrees(th)
    c = float(np.corrcoef(s[50:-50], thd_deg[50:-50])[0, 1])
    # direction presence at full amplitude (sign asserted below
    # against the static formula — no new convention)
    assert abs(c) > 0.8, c
    assert 6.0 < float(np.percentile(np.abs(s[50:-50]), 95)) < 12.0
    # same sign as the static formula on the same tilt (no new convention)
    st = np.array([shift_from_gravity(
        np.array([0.0, g * np.cos(a), g * np.sin(a)]), Map())
        for a in th[50:-50:50]])
    assert np.sign(np.median(s[50:-50:50])) == np.sign(np.median(st))


def test_coordinated_turn_no_bank():
    dt, n = 0.01, 2000
    t = np.arange(n) * dt
    g = 9.81
    # yawing at 7 deg/s for 20 s (sustained: the rate gate must fire).
    # Yaw is the vendor column 1 here only as filler; the gate reads the
    # VQF yaw rate, which spins under body yaw motion.
    gyro = np.column_stack([np.zeros(n), np.full(n, 7.0), np.zeros(n)])
    rng = np.random.default_rng(0)
    accel = np.column_stack([rng.normal(0, 0.15, n),
                             np.full(n, g) + rng.normal(0, 0.15, n),
                             np.full(n, g) + rng.normal(0, 0.15, n)])
    s, _ps, info = VL.level_shifts(t, gyro, accel, Map())
    naive = np.array([shift_from_gravity(accel[i], Map())
                      for i in range(n)])
    assert float(np.percentile(np.abs(s - np.median(s)), 95)) < 10.0, info
    # the gate did work (not VQF alone): it fired, and the ungated raw
    # spread exceeds the held output (review R2)
    assert info["n_turns"] >= 1, info
    assert info["raw_p95"] > float(
        np.percentile(np.abs(s - np.median(s)), 95)), info
    # fail-old: the same formula on raw accel sits banked ~45 deg
    assert abs(float(np.median(naive))) > 20.0, float(np.median(naive))


def test_bridge_spin_about_vertical():
    # (d) rigid spin about WORLD vertical, fixed 15-deg body tilt, calm
    # both sides: the roll-slot shift swings through the turn while the
    # world reference is fixed. The bridge must track it (<4 deg);
    # the old constant hold fails by the swing amplitude.
    dt = 0.01
    calm_s, turn_s = 3.0, 12.0
    n_c, n_t = int(calm_s / dt), int(turn_s / dt)
    n = 2 * n_c + n_t
    t = np.arange(n) * dt
    yaw_rate = 10.0  # deg/s about world vertical through the turn
    psi = np.zeros(n)
    psi[n_c:n_c + n_t] = np.radians(yaw_rate) * np.arange(n_t) * dt
    tilt = np.radians(15.0)
    Rx = np.array([[1, 0, 0], [0, np.cos(tilt), -np.sin(tilt)],
                   [0, np.sin(tilt), np.cos(tilt)]])
    up0 = Rx @ np.array([0.0, 0.0, 1.0])
    # spin psi about world z: the tilted up-vector rotates by -psi in body
    up_body = np.array([[up0[0] * np.cos(p) + up0[1] * np.sin(p),
                         -up0[0] * np.sin(p) + up0[1] * np.cos(p), up0[2]]
                        for p in psi])
    g = 9.81
    # up-positive convention (pipeline-wide: rest raw[1] = +g); raw via
    # the code's post-fix frame body = (-raw[2], -raw[0], +raw[1])
    acc_body = g * up_body
    # raw columns via the X4 signed permutation (Map signs pre-det-fix;
    # level_shifts derives the handedness itself)
    gyro = np.zeros((n, 3))
    accel = np.zeros((n, 3))
    w_body = np.degrees(np.radians(yaw_rate)) * up_body
    w_body[:n_c] = 0.0
    w_body[n_c + n_t:] = 0.0
    # raw columns via the code's post-fix frame:
    # body = (-raw[2], -raw[0], +raw[1])
    gyro[:, 2] = -w_body[:, 0]
    gyro[:, 0] = -w_body[:, 1]
    gyro[:, 1] = +w_body[:, 2]
    accel[:, 2] = -acc_body[:, 0]
    accel[:, 0] = -acc_body[:, 1]
    accel[:, 1] = +acc_body[:, 2]
    s, _ps, info = VL.level_shifts(t, gyro, accel, Map())
    true = np.array([shift_from_gravity(accel[i], Map())
                     for i in range(n)])
    mid = slice(n_c, n_c + n_t)
    err = float(np.median(np.abs(s[mid] - true[mid])))
    assert info["n_bridged"] >= 1, info
    assert err < 4.0, (err, info)
    # fail-old: the constant hold misses the swing
    hold_err = float(np.median(np.abs(
        np.median(s[:n_c]) - true[mid])))
    assert hold_err > 2 * err, (hold_err, err)


def test_slalom_cycle_cancels_lateral():
    # (f) two-leg slalom, yaw +-20 deg/s, lateral +-3 m/s^2 alternating
    # with the legs, fixed 15-deg tilt, calm ends: VQF absorbs each
    # leg's lateral as gravity (per-leg anchors lie), but the cycle
    # mean cancels it. Shifts must track TRUE body-gravity (<6 deg);
    # per-leg innov anchors fail by the lateral tilt (~17 deg).
    dt = 0.01
    n_c, n_t = 300, 1000
    n = 2 * n_c + 2 * n_t
    t = np.arange(n) * dt
    yaw_rate = 20.0
    psi = np.zeros(n)
    psi[n_c:n_c + n_t] = np.radians(yaw_rate) * np.arange(n_t) * dt
    psi[n_c + n_t:n_c + 2 * n_t] = (
        np.radians(yaw_rate) * n_t * dt
        - np.radians(yaw_rate) * np.arange(n_t) * dt)
    tilt = np.radians(15.0)
    Rx = np.array([[1, 0, 0], [0, np.cos(tilt), -np.sin(tilt)],
                   [0, np.sin(tilt), np.cos(tilt)]])
    up0 = Rx @ np.array([0.0, 0.0, 1.0])
    up_body = np.array([[up0[0] * np.cos(p) + up0[1] * np.sin(p),
                         -up0[0] * np.sin(p) + up0[1] * np.cos(p), up0[2]]
                        for p in psi])
    g = 9.81
    lat = np.zeros(n)
    lat[n_c:n_c + n_t] = 3.0
    lat[n_c + n_t:n_c + 2 * n_t] = -3.0
    # lateral along body-x (centripetal, alternating with the legs)
    acc_body = g * up_body + np.column_stack(
        [lat, np.zeros(n), np.zeros(n)])
    w_body = np.zeros((n, 3))
    dpsi = np.gradient(psi, dt)
    for i in range(3):
        w_body[:, i] = dpsi * up_body[:, i]
    w_body[:n_c] = 0.0
    w_body[n_c + 2 * n_t:] = 0.0
    class Map:
        yaw = (1, -1)
        pitch = (2, -1)
        roll = (0, -1)
    gyro = np.zeros((n, 3))
    accel = np.zeros((n, 3))
    gyro[:, 2] = -np.degrees(w_body[:, 0])
    gyro[:, 0] = -np.degrees(w_body[:, 1])
    gyro[:, 1] = +np.degrees(w_body[:, 2])
    accel[:, 2] = -acc_body[:, 0]
    accel[:, 0] = -acc_body[:, 1]
    accel[:, 1] = +acc_body[:, 2]
    s, _ps, info = VL.level_shifts(t, gyro, accel, Map())
    # truth: lateral-free gravity through the post-fix frame
    # body = (-raw[2], -raw[0], +raw[1]) -> raw = (-b1, +b2, -b0)
    true = np.array([shift_from_gravity(
        np.array([-g * u[1], g * u[2], -g * u[0]]), Map())
        for u in up_body])
    mid = slice(n_c, n_c + 2 * n_t)
    err = float(np.median(np.abs(s[mid] - true[mid])))
    # flip anchors cut the lateral-tilt error (~17 deg per leg) to
    # ~6 deg; the rest is gyro-carry drift plus flip-instant transients
    assert err < 8.0, (err, info)


def test_pitch_axis_complements_roll():
    # (g) full-tilt: static 20-deg pitch-forward tilt reads ~20 deg in
    # the pitch channel and ~0 in roll; roll formula untouched.
    from steadycut.stabilization.level import tilt_from_gravity
    g = 9.81
    p, r = tilt_from_gravity(np.array(
        [g * np.sin(np.radians(20.0)), g * np.cos(np.radians(20.0)),
         0.0]), Map())
    assert abs(p - 20.0) < 1.0, (p, r)
    assert abs(r) < 1.0, (p, r)


def test_up_convention_matches_static():
    # (e) z-up pin: on calm tilted data the VQF-derived body-up must
    # agree with the static accel direction (validates _body_up_from_R
    # including the det-derived handedness on the X4 map).
    dt, n = 0.01, 400
    t = np.arange(n) * dt
    tilt = np.radians(20.0)
    g = 9.81
    gyro = np.zeros((n, 3))
    accel = np.column_stack([np.zeros(n),
                             np.full(n, g * np.cos(tilt)),
                             np.full(n, g * np.sin(tilt))])
    s, _ps, _ = VL.level_shifts(t, gyro, accel, Map())
    assert abs(float(np.median(s)) - float(shift_from_gravity(
        np.array([0.0, g * np.cos(tilt), g * np.sin(tilt)]),
        Map()))) < 1.0
    # B1: path times are clip-relative; interpolating them against
    # absolute IMU times parks every point before xp[0] (one constant
    # from before the window). resample_shifts subtracts start.
    imu_t = np.arange(0.0, 20.0, 0.01) + 240.0
    sh = np.sin(imu_t)  # varying: a constant output proves the bug
    path_t = np.arange(-15.0, 30.0, 1.0)  # clip-relative, start=240
    got = VL.resample_shifts(path_t, imu_t, sh, 240.0)
    assert float(np.std(got)) > 0.1, "constant: clock mismatch"
    # and it tracks the right values, not just varies
    want = np.interp(path_t, imu_t - 240.0, sh)
    assert np.allclose(got, want)


def test_static_tilt_carried():
    dt, n = 0.01, 500
    t = np.arange(n) * dt
    g = 9.81
    th = np.radians(30.0)
    gyro = np.zeros((n, 3))
    accel = np.column_stack([np.zeros(n), np.full(n, g * np.cos(th)),
                             np.full(n, g * np.sin(th))])
    s, _ps, info = VL.level_shifts(t, gyro, accel, Map())
    st = shift_from_gravity(
        np.array([0.0, g * np.cos(th), g * np.sin(th)]), Map())
    assert abs(float(np.median(s[100:-100])) - st) < 3.0
    # A plain settled window is neither refused nor degraded: the
    # degraded flag is present only when the leveller sets it.
    assert "refused" not in info and "degraded" not in info, info


def test_unbridged_turn_majority_ships_degraded():
    # Calm ends around one 25 s turn: the frozen span exceeds the
    # 20 s gyro-carry cap in bridge_spans, so it stays unbridged and
    # ships on its constant hold. turn_frac > 0.5 with unbridged
    # spans do not refuse; flagged degraded applies. The
    # settled calm samples are the anchor that keeps this a ship:
    # they carry the direct VQF shift the hold is taken from.
    dt = 0.01
    n_c, n_t = 400, 2500
    n = 2 * n_c + n_t
    t = np.arange(n) * dt
    gyro = np.zeros((n, 3))
    gyro[n_c:n_c + n_t, 1] = 10.0
    accel = np.zeros((n, 3))
    accel[:, 1] = 9.81
    s, _ps, info = VL.level_shifts(t, gyro, accel, Map())
    assert float(info["turn_frac"]) > 0.5, info
    assert int(info["n_unbridged"]) >= 1 and info["n_bridged"] == 0, info
    assert "refused" not in info, info
    assert info["degraded"] is True, info
    assert np.all(np.isfinite(s))


def _sine_tilt(freq, axis="roll", amp_deg=10.0, dur_s=20.0, dt=0.01):
    """Rigid tilt oscillation: (t, gyro, accel, tilt_deg) fixtures.

    Roll oscillates about raw-x (gravity rotates columns 1->2);
    pitch about raw-z (gravity rotates columns 1->0).
    """
    n = int(dur_s / dt)
    t = np.arange(n) * dt
    th = np.radians(amp_deg * np.sin(2 * np.pi * freq * t))
    thd = np.radians(amp_deg * 2 * np.pi * freq
                     * np.cos(2 * np.pi * freq * t))
    gyro = np.zeros((n, 3))
    accel = np.zeros((n, 3))
    g = 9.81
    if axis == "roll":
        gyro[:, 0] = np.degrees(thd)
        accel[:, 1] = g * np.cos(th)
        accel[:, 2] = g * np.sin(th)
    else:
        gyro[:, 2] = np.degrees(thd)
        accel[:, 0] = g * np.sin(th)
        accel[:, 1] = g * np.cos(th)
    return t, gyro, accel, np.degrees(th)


def _gain(truth, out, dt=0.01):
    """Regression gain of out on truth over the interior (3 s ends
    dropped: VQF start-up and smoother edges)."""
    lo, hi = int(3.0 / dt), len(out) - int(3.0 / dt)
    a = np.column_stack([truth[lo:hi], np.ones(hi - lo)])
    coef, *_ = np.linalg.lstsq(a, out[lo:hi], rcond=None)
    return float(coef[0])


def test_settled_roll_tau_tracks_a_fast_tilt():
    # Scoped to an adaptive window: the caller hands in the settled
    # tau (the builder does so only where its corner predicate
    # held; see test_profile_pipeline). With that tau, settled
    # samples smooth at 0.5 s: a 0.2 Hz roll tilt (the band pixel
    # validation showed is real camera motion) passes at >= 0.5
    # gain -- a tau-3 two-pass gain there is ~0.07 -- while
    # 5 Hz vibration is still attenuated to <= 0.01.
    t, gyro, accel, th = _sine_tilt(0.2)
    s, _ps, info = VL.level_shifts(t, gyro, accel, Map())
    assert info["roll_tau_settled_s"] == VL.LEVEL_TAU_S, info
    assert abs(_gain(th, s)) <= 0.15, _gain(th, s)
    s, _ps, info = VL.level_shifts(
        t, gyro, accel, Map(), settled_tau_s=VL.LEVEL_TAU_SETTLED_S)
    assert info["roll_tau_settled_s"] == VL.LEVEL_TAU_SETTLED_S, info
    assert "degraded" not in info and "refused" not in info, info
    assert _gain(th, s) >= 0.5, _gain(th, s)
    t, gyro, accel, th = _sine_tilt(5.0)
    s, _ps, _info = VL.level_shifts(
        t, gyro, accel, Map(), settled_tau_s=VL.LEVEL_TAU_SETTLED_S)
    assert abs(_gain(th, s)) <= 0.01, _gain(th, s)


def test_pitch_smoothing_stays_at_tau3():
    # Pitch smoothing stays at tau 3 (the sweep never measured pitch): a
    # 0.2 Hz pitch tilt passes at a tau-3 two-pass gain
    # (~0.07), not at the settled roll gain (>= 0.5 above).
    t, gyro, accel, th = _sine_tilt(0.2, axis="pitch")
    _s, ps, info = VL.level_shifts(
        t, gyro, accel, Map(), settled_tau_s=VL.LEVEL_TAU_SETTLED_S)
    assert info["roll_tau_settled_s"] == VL.LEVEL_TAU_SETTLED_S, info
    assert abs(_gain(th, ps)) <= 0.15, _gain(th, ps)


def _slalom_fixture():
    """Two-leg slalom fixture as in test_slalom_cycle_cancels_lateral:
    (t, gyro, accel, n_calm, n_leg) with calm ends around the legs."""
    dt = 0.01
    n_c, n_t = 300, 1000
    n = 2 * n_c + 2 * n_t
    t = np.arange(n) * dt
    yaw_rate = 20.0
    psi = np.zeros(n)
    psi[n_c:n_c + n_t] = np.radians(yaw_rate) * np.arange(n_t) * dt
    psi[n_c + n_t:n_c + 2 * n_t] = (
        np.radians(yaw_rate) * n_t * dt
        - np.radians(yaw_rate) * np.arange(n_t) * dt)
    tilt = np.radians(15.0)
    Rx = np.array([[1, 0, 0], [0, np.cos(tilt), -np.sin(tilt)],
                   [0, np.sin(tilt), np.cos(tilt)]])
    up0 = Rx @ np.array([0.0, 0.0, 1.0])
    up_body = np.array([[up0[0] * np.cos(p) + up0[1] * np.sin(p),
                         -up0[0] * np.sin(p) + up0[1] * np.cos(p), up0[2]]
                        for p in psi])
    g = 9.81
    lat = np.zeros(n)
    lat[n_c:n_c + n_t] = 3.0
    lat[n_c + n_t:n_c + 2 * n_t] = -3.0
    acc_body = g * up_body + np.column_stack(
        [lat, np.zeros(n), np.zeros(n)])
    w_body = np.zeros((n, 3))
    dpsi = np.gradient(psi, dt)
    for i in range(3):
        w_body[:, i] = dpsi * up_body[:, i]
    w_body[:n_c] = 0.0
    w_body[n_c + 2 * n_t:] = 0.0
    gyro = np.zeros((n, 3))
    accel = np.zeros((n, 3))
    gyro[:, 2] = -np.degrees(w_body[:, 0])
    gyro[:, 1] = +np.degrees(w_body[:, 2])
    gyro[:, 0] = -np.degrees(w_body[:, 1])
    accel[:, 2] = -acc_body[:, 0]
    accel[:, 0] = -acc_body[:, 1]
    accel[:, 1] = +acc_body[:, 2]
    return t, gyro, accel, n_c, n_t


def test_frozen_span_keeps_the_slow_tau(monkeypatch):
    # Frozen spans smooth at tau 3 even though the window is not
    # degraded (both slalom legs bridge). Differential pin: raising
    # the settled tau to 3 must not move deep-frozen samples (their
    # tau is already 3; the smoother's settled history has decayed
    # by the leg midpoints), but must move calm samples. A frozen
    # span smoothed at the settled tau would move by the swing
    # attenuation at the midpoints (measured 6-11 deg here).
    t, gyro, accel, n_c, n_t = _slalom_fixture()
    s, _ps, info = VL.level_shifts(
        t, gyro, accel, Map(), settled_tau_s=VL.LEVEL_TAU_SETTLED_S)
    assert info["n_bridged"] >= 1 and "degraded" not in info, info
    assert info["roll_tau_settled_s"] == VL.LEVEL_TAU_SETTLED_S, info
    monkeypatch.setattr(VL, "LEVEL_TAU_SETTLED_S", VL.LEVEL_TAU_S)
    s_slow, _ps2, info2 = VL.level_shifts(
        t, gyro, accel, Map(), settled_tau_s=VL.LEVEL_TAU_SETTLED_S)
    assert info2["roll_tau_settled_s"] == VL.LEVEL_TAU_S, info2
    for a in (n_c, n_c + n_t):
        mid = a + n_t // 2
        assert abs(float(s[mid] - s_slow[mid])) < 1.0, (
            mid, float(s[mid]), float(s_slow[mid]))
    # the patch really took effect on settled samples
    assert float(np.abs(s[:n_c] - s_slow[:n_c]).max()) > 1.0


def test_degraded_window_never_takes_the_settled_tau(monkeypatch):
    # Degraded guard: a turn-majority window with unbridged spans
    # ships tau 3 everywhere, bit-identical to the pre-adaptive
    # behaviour. Differential pin: changing the settled tau must
    # not change any output sample on a degraded window (if the
    # degraded path read the settled tau, the outputs would now
    # differ wherever the hold/rejoin series moves).
    dt = 0.01
    n_c, n_t = 400, 2500
    n = 2 * n_c + n_t
    t = np.arange(n) * dt
    gyro = np.zeros((n, 3))
    gyro[n_c:n_c + n_t, 1] = 10.0
    accel = np.zeros((n, 3))
    accel[:, 1] = 9.81
    s, ps, info = VL.level_shifts(
        t, gyro, accel, Map(), settled_tau_s=VL.LEVEL_TAU_SETTLED_S)
    assert info["degraded"] is True, info
    assert info["roll_tau_settled_s"] == VL.LEVEL_TAU_S, info
    monkeypatch.setattr(VL, "LEVEL_TAU_SETTLED_S", 0.05)
    s2, ps2, info2 = VL.level_shifts(
        t, gyro, accel, Map(), settled_tau_s=VL.LEVEL_TAU_SETTLED_S)
    assert info2["roll_tau_settled_s"] == VL.LEVEL_TAU_S, info2
    assert np.array_equal(s, s2)
    assert np.array_equal(ps, ps2)


def test_turn_majority_without_any_anchor_refuses():
    # The whole window is one frozen turn: zero bridged spans and
    # zero settled samples (every sample sits in a frozen span), so
    # no anchor exists at all and the constant hold would come from
    # frozen raw samples. That is the remaining turn refusal.
    dt, n = 0.01, 3000
    t = np.arange(n) * dt
    gyro = np.zeros((n, 3))
    gyro[:, 1] = 10.0
    accel = np.zeros((n, 3))
    accel[:, 1] = 9.81
    _s, _ps, info = VL.level_shifts(t, gyro, accel, Map())
    assert float(info["turn_frac"]) > 0.5, info
    assert info["n_bridged"] == 0 and int(info["n_unbridged"]) >= 1, info
    assert "degraded" not in info, info
    assert "no gravity reference" in info["refused"], info
    assert "no settled" in info["refused"], info


def test_inverted_attitude_refuses_and_names_the_axis_map():
    # Static upside-down: gravity reads -g in its raw column. The
    # hard refusal names the axis map so the map is the first thing
    # checked, instead of a bare inverted-attitude verdict.
    dt, n = 0.01, 500
    t = np.arange(n) * dt
    gyro = np.zeros((n, 3))
    accel = np.tile([0.0, -9.81, 0.0], (n, 1))
    _s, _ps, info = VL.level_shifts(t, gyro, accel, Map())
    reason = info["refused"]
    assert "inverted attitude" in reason, info
    assert "axis map" in reason, info
    assert "pitch=(2, -1)" in reason, info
    assert "roll=(0, -1)" in reason, info
    assert "yaw=(1, -1)" in reason, info
    assert "degraded" not in info, info


def test_missing_vqf_is_a_refusal_not_an_exception(monkeypatch):
    # ImportError at the VQF boundary comes back as a refusal reason
    # in the normal return shape, never as a traceback escaping
    # level_shifts (the builder may already have spent a sync scan).
    import sys
    monkeypatch.setitem(sys.modules, "vqf", None)
    dt, n = 0.01, 500
    t = np.arange(n) * dt
    gyro = np.zeros((n, 3))
    accel = np.tile([0.0, 9.81, 0.0], (n, 1))
    s, ps, info = VL.level_shifts(t, gyro, accel, Map())
    assert info["refused"].startswith("vqf level failed:"), info
    assert ("ImportError" in info["refused"]
            or "ModuleNotFoundError" in info["refused"]), info
    assert np.all(s == 0) and np.all(ps == 0)


def test_nonfinite_samples_are_a_refusal_not_an_exception():
    # One NaN accel sample would poison every shift downstream;
    # it refuses instead of shipping NaN slots.
    dt, n = 0.01, 500
    t = np.arange(n) * dt
    gyro = np.zeros((n, 3))
    accel = np.tile([0.0, 9.81, 0.0], (n, 1))
    accel[10, 1] = np.nan
    s, _ps, info = VL.level_shifts(t, gyro, accel, Map())
    assert "non-finite" in info["refused"], info
    assert np.all(np.isfinite(s))
