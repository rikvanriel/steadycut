"""Aim construction and projection compose pins.

The framing sources (policy framing pitch, a pitch depression, a
constant or tracked yaw bias, an absolute pitch aim, and world aim
anchors) all land on one Aim; compose() is the only writer of the
renderer slots. These pins fix the merged pitch semantics and the
pitch-aim composition against the stabilisation correction:

- unleveled: slot pitch is correction pitch plus the Aim pitch
  (the framing pitch), exactly once;
- levelled: the levelled pitch already is the absolute slot pitch,
  so the framing pitch contributes nothing and the Aim pitch field
  carries only the depression offset on the levelled pitch;
- pitch aim: the constant aim pitch is added to the stabilisation
  pitch correction in projection, so the delivered pitch is
  constant against the stabilised trend instead of constant in the
  slot frame (a constant slot pitch would fail the second pin and
  the pitch-aim pin below).
"""

import numpy as np
import pytest

from steadycut.core.pipeline import compose_slots
from steadycut.framing.aim import Aim, WorldAimContext, build_aim, compose
from steadycut.stabilization.path import PathPoint, StabPath


def _stab(pitches, *, levelled=False, yaws=None, rolls=None, times=None):
    n = len(pitches)
    times = [float(i) for i in range(n)] if times is None else times
    yaws = [0.0] * n if yaws is None else yaws
    rolls = [0.0] * n if rolls is None else rolls
    return StabPath(
        tuple(PathPoint(t=float(t), yaw=float(y), pitch=float(p),
                        roll=float(r), fov=100.0)
              for t, y, p, r in zip(times, yaws, pitches, rolls)),
        pitch_is_levelled=levelled)


def test_compose_adds_framing_pitch_and_constant_yaw_bias_once():
    stab = _stab([1.0, -2.0], yaws=[10.0, 20.0], rolls=[3.0, 4.0])
    slots = compose(build_aim(stab, -12.0, yaw_bias=2.5), stab)
    assert [s.pitch for s in slots] == [-11.0, -14.0]
    assert [s.yaw for s in slots] == [12.5, 22.5]
    assert [s.roll for s in slots] == [3.0, 4.0]
    assert [s.t for s in slots] == [0.0, 1.0]
    assert [s.fov for s in slots] == [100.0, 100.0]


def test_yaw_track_unwraps_and_applies_after_the_constant_bias():
    stab = _stab([0.0, 0.0, 0.0], times=[0.0, 5.0, 10.0])
    aim = build_aim(stab, 0.0, yaw_bias=1.0,
                    yaw_track_anchors=[(0.0, 170.0), (10.0, -170.0)])
    slots = compose(aim, stab)
    # 170 -> -170 unwraps to 170 -> 190 (the short way); the constant
    # bias lands first, the tracked offset second, as it always has.
    assert [s.yaw for s in slots] == [171.0, 181.0, 191.0]


def test_levelled_path_discards_framing_pitch_and_carries_depression():
    stab = _stab([-20.0, -7.5], levelled=True)
    plain = compose(build_aim(stab, -10.0), stab)
    assert [s.pitch for s in plain] == [-20.0, -7.5]
    depressed = compose(build_aim(stab, -10.0, pitch_depression=-5.0),
                        stab)
    assert [s.pitch for s in depressed] == [-25.0, -12.5]
    legacy = compose_slots(stab, -10.0)
    assert [s.pitch for s in legacy] == [-20.0, -7.5]


def test_depression_drops_without_an_applied_level_backend():
    stab = _stab([99.0, 99.0])
    aim = build_aim(stab, -10.0, pitch_depression=-5.0)
    assert aim.depression is None
    assert [s.pitch for s in compose(aim, stab)] == [89.0, 89.0]


def test_pitch_aim_composes_against_the_stabilised_pitch():
    stab = _stab([10.0, -4.0, 0.0])
    slots = compose(build_aim(stab, -12.0, pitch_aim=-5.0), stab)
    # The aim constant rides the correction: the delivered pitch is
    # constant against the stabilised trend, not a constant slot.
    # Holding the slot at -5 (a fixed-slot overwrite) fails this pin.
    assert [s.pitch for s in slots] == [5.0, -9.0, -5.0]
    assert [s.pitch - p.pitch for s, p in zip(slots, stab)] == [-5.0] * 3


def test_pitch_aim_on_a_levelled_path_adds_to_the_levelled_pitch():
    stab = _stab([10.0, -4.0], levelled=True)
    slots = compose(build_aim(stab, -12.0, pitch_aim=-5.0), stab)
    assert [s.pitch for s in slots] == [5.0, -9.0]


def test_pitch_aim_and_depression_are_mutually_exclusive():
    stab = _stab([0.0])
    with pytest.raises(ValueError, match="mutually exclusive"):
        build_aim(stab, -12.0, pitch_aim=-5.0, pitch_depression=-5.0)


def test_mismatched_yaw_track_and_missing_world_context_refuse():
    stab = _stab([0.0, 0.0])
    with pytest.raises(ValueError, match="yaw_track"):
        compose(Aim(yaw_track=(1.0,)), stab)
    with pytest.raises(ValueError, match="world"):
        compose(Aim(world_anchors=((0.0, 10.0, -5.0),)), stab)


def test_world_coverage_composes_through_the_absolute_aim_unchanged():
    from steadycut.framing.subject_coords import apply_absolute_aim, body_attitudes
    from steadycut.ingest.cameras.profiles import AxisMap

    axis_map = AxisMap(yaw=(1, -1), pitch=(2, -1), roll=(0, -1))
    t = np.arange(0.0, 3.0, 0.05)
    gyro = np.zeros((len(t), 3))
    gyro[:, 1] = 5.0 * np.sin(t)
    gyro[:, 0] = 3.0 * np.cos(0.5 * t)
    t_stamps, q_w = body_attitudes(t, gyro, axis_map)
    stab = _stab([1.0, -2.0, 0.5], times=[0.5, 1.0, 1.5],
                 yaws=[2.0, -1.0, 0.0], rolls=[4.0, 5.0, 6.0])
    anchors = ((0.5, 10.0, -5.0), (1.5, 20.0, 0.0))
    ctx = WorldAimContext(t_stamps=t_stamps, q_w=q_w,
                          gravity_up_world=None,
                          gravity_body_transform=None)
    aim = build_aim(stab, -12.0, world_anchors=anchors,
                    coverage=(0.5, 1.5), world_context=ctx)
    got = compose(aim, stab)
    base = compose(build_aim(stab, -12.0), stab)
    want, covered = apply_absolute_aim(base, list(anchors), t_stamps, q_w)
    assert covered == [0, 1, 2]
    assert got == want


def test_compose_carries_coverage_taper_info():
    """compose() reports the edge taper it blended, delta included.

    Dense knots straddle the entry window so points actually blend;
    the reported entry delta is the axis angle between the base
    slot at c0 (the no-anchor compose at that knot, identity
    attitude) and the aim rotation there, and entry_s is its
    clamp(delta/240, 0.3, 1.0). Without world anchors there is no
    taper to carry.
    """
    from steadycut.framing.subject_coords import view_matrix
    t_stamps = np.arange(0.0, 3.0, 0.05)
    q_w = np.tile(np.array([1.0, 0.0, 0.0, 0.0]),
                   (len(t_stamps), 1))
    times = [round(0.1 * k, 10) for k in range(21)]
    stab = _stab([0.0] * len(times), times=times)
    anchors = ((1.0, 60.0, 0.0), (1.5, 60.0, 0.0))
    ctx = WorldAimContext(t_stamps=t_stamps, q_w=q_w)
    aim = build_aim(stab, 0.0, world_anchors=anchors,
                    coverage=(1.0, 1.5), world_context=ctx)
    got = compose(aim, stab)
    taper = getattr(got, "coverage_taper", None)
    assert taper is not None
    assert taper["tapered"] is True
    base = compose(build_aim(stab, 0.0), stab)
    at_c0 = next(p for p in base if p.t == 1.0)
    rel = (view_matrix(at_c0.yaw, at_c0.pitch, at_c0.roll)
           @ view_matrix(60.0, 0.0, 0.0).T)
    delta = float(np.degrees(np.arccos(
        np.clip((np.trace(rel) - 1.0) / 2.0, -1.0, 1.0))))
    assert taper["entry_delta_deg"] == pytest.approx(delta)
    assert taper["entry_s"] == pytest.approx(
        min(1.0, max(0.3, delta / 240.0)))
    plain = compose(build_aim(stab, 0.0), stab)
    assert getattr(plain, "coverage_taper", None) is None
