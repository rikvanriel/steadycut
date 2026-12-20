"""Framing aim and its projection onto renderer slots.

Stabilisation produces corrections; framing selects the target the
delivered view should hold; projection is the only place the two
meet, and the only writer of all three renderer slots. An Aim is
that target selection and nothing else: it carries no attitude, no
smoothing and no levelling of its own.

Pitch lives in ONE Aim field. Its semantics depend on what the
stabilisation path already carries, and the merge is stated here
once so no later branch re-decides it:

- Unleveled path: the Aim pitch is the framing pitch, and the slot
  pitch is the stabilisation pitch correction plus it.
- Levelled path (``StabPath.pitch_is_levelled``): the path pitch
  already is the absolute levelled slot pitch, so the framing
  pitch contributes nothing -- the Aim pitch base is zero and the
  field carries only the depression offset over the levelled
  pitch. The depression therefore applies on the Aim pitch field
  (effective pitch = Aim pitch + depression), here and nowhere
  else. A requested depression whose levelling backend refused
  never reaches the Aim: ``build_aim`` drops it, and the caller
  records the drop in its certificate.
- Pitch aim: the Aim pitch is the requested constant, composed
  against the stabilisation pitch correction in projection
  (slot pitch = correction pitch + aim pitch), so the delivered
  pitch is constant against the stabilised trend. Holding the
  slot pitch itself constant instead would deliver a pitch that
  drifts with the raw attitude the correction exists to remove.
  On a levelled path the same composition adds the aim to the
  levelled pitch (slot pitch = levelled pitch + aim), the number
  a pitch depression of the aim value would produce over the
  levelled pitch; the two intents stay mutually exclusive.

Yaw is a constant offset plus an optional tracked offset series,
applied in that order. World aim anchors (subject coverage) carry
their own coverage interval; inside it the projection composes the
full target rotation through the gyro-integrated world attitude
the anchors were measured in, unchanged, and replaces all three
slots. Just outside coverage the two rotations blend over an edge
taper ending at the coverage edge (see `apply_absolute_aim`), so
the replacement never steps the view in one frame; further out
the base composition above stands.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class WorldAimContext:
    """Gyro-integrated world attitude for absolute-aim composition.

    ``t_stamps``/``q_w`` are the shifted stamps and BODY->WORLD
    quaternions of the subject world (identity at the first sample
    of the whole file); anchors are only meaningful in that world.
    ``gravity_up_world`` is the gravity-up unit vector in the same
    world and ``gravity_body_transform`` the signed diagonal read
    back into the sphere frame, both as ``apply_absolute_aim``
    takes them.
    """
    t_stamps: object
    q_w: object
    gravity_up_world: object = None
    gravity_body_transform: object = None


@dataclass(frozen=True)
class Aim:
    """One framing target: yaw offset, pitch intent, coverage spans.

    ``yaw`` is a constant slot-yaw offset in degrees;
    ``yaw_track`` is an optional per-point tracked yaw offset
    series aligned with the stabilisation path points, applied
    after the constant. ``pitch`` is the single merged pitch field
    (see the module docstring); ``depression`` is the offset that
    applies on it when a levelled backend applied, else None.
    ``pitch_aim`` marks a pitch-aim aim, whose constant composes
    against the stabilisation pitch rather than replacing it.
    ``coverage`` is the world-anchor interval on the path clock,
    or None when no world anchors ride on this aim.
    ``world_anchors`` are (t, yaw_deg, pitch_deg) on the absolute
    media clock of ``world_context``; ``world_start`` converts
    path times to that clock.
    """
    yaw: float = 0.0
    pitch: float = 0.0
    coverage: tuple[float, float] | None = None
    depression: float | None = None
    pitch_aim: bool = False
    yaw_track: tuple[float, ...] | None = None
    world_anchors: tuple[tuple[float, float, float], ...] = ()
    world_context: WorldAimContext | None = None
    world_start: float = 0.0


def yaw_bias_track_offsets(anchors, times):
    """Tracked yaw-bias anchors -> per-point offsets.

    Anchors are (t, deg) on the path clock. Their values are
    unwrapped before lerping, so a seam-crossing follow (170 ->
    -170, i.e. 170 -> 190) takes the short way; lerping the wrapped
    anchors would interpolate the long way round.
    """
    from steadycut.render.reframe import lerp_bias_anchors, unwrap_deg_series

    ordered = sorted(((float(t), float(b)) for t, b in anchors),
                       key=lambda ab: ab[0])
    unwrapped = unwrap_deg_series([b for _, b in ordered])
    pairs = [(t, float(b)) for (t, _), b in zip(ordered, unwrapped)]
    return tuple(lerp_bias_anchors(pairs, float(t)) for t in times)


def build_aim(stab_path, framing_pitch, *, yaw_bias=0.0,
              yaw_track_anchors=None, pitch_aim=None,
              pitch_depression=None, world_anchors=(), coverage=None,
              world_context=None, world_start=0.0):
    """The Aim for one render: merge every framing source into one.

    ``stab_path`` is read only for its levelled mark and its point
    times (for the tracked yaw offsets). Pitch-aim and depression
    are alternative pitch intents and refuse together. A
    depression lands only on a levelled path: on an unleveled one
    (including a refused levelling backend) it is dropped here, so
    projection can never apply a depression the caller has already
    certificated as dropped.
    """
    if pitch_aim is not None and pitch_depression is not None:
        raise ValueError(
            "pitch aim and pitch depression are mutually exclusive: "
            "pass one pitch intent")
    levelled = bool(getattr(stab_path, "pitch_is_levelled", False))
    if pitch_aim is not None:
        pitch = float(pitch_aim)
        depression = None
        is_aim = True
    elif levelled:
        pitch = 0.0
        depression = (None if pitch_depression is None
                      else float(pitch_depression))
        is_aim = False
    else:
        pitch = float(framing_pitch)
        depression = None
        is_aim = False
    yaw_track = None
    if yaw_track_anchors is not None:
        yaw_track = yaw_bias_track_offsets(
            yaw_track_anchors, [p.t for p in stab_path])
    return Aim(yaw=float(yaw_bias), pitch=pitch, coverage=coverage,
               depression=depression, pitch_aim=is_aim,
               yaw_track=yaw_track,
               world_anchors=tuple(world_anchors),
               world_context=world_context, world_start=float(world_start))


def compose(aim: Aim, stab_path):
    """Renderer slots from a stabilisation path and its aim.

    The one place framing enters the slots: yaw takes the constant
    offset then the tracked series, pitch takes the merged Aim
    pitch field (plus its depression offset) against the path
    pitch -- unchanged for a levelled path with neither, so its
    absolute levelled pitches pass through bit for bit -- and roll,
    t and fov pass through. World anchors, when present, then
    replace yaw/pitch/roll inside their coverage through the
    absolute-aim composition, blended in over the edge taper
    outside it; the base slots they replace were composed exactly
    as they are outside coverage. The returned points carry the
    taper as ``coverage_taper`` when the subclass is preserved.
    """
    from steadycut.render.reframe import ControlPoint

    points = list(stab_path)
    if aim.yaw_track is not None and len(aim.yaw_track) != len(points):
        raise ValueError(
            "yaw_track offsets must align with the stabilisation "
            f"path points ({len(aim.yaw_track)} offsets, "
            f"{len(points)} points)")
    effective_pitch = (aim.pitch + aim.depression
                       if aim.depression is not None else aim.pitch)
    levelled = bool(getattr(stab_path, "pitch_is_levelled", False))
    levelled_passthrough = (levelled and not aim.pitch_aim
                            and aim.depression is None and aim.pitch == 0.0)
    out = []
    for i, q in enumerate(points):
        yaw = q.yaw
        if aim.yaw != 0.0:
            yaw = float(yaw) + float(aim.yaw)
        if aim.yaw_track is not None:
            yaw = float(yaw) + float(aim.yaw_track[i])
        pitch = (float(q.pitch) if levelled_passthrough
                 else float(q.pitch) + float(effective_pitch))
        out.append(ControlPoint(t=q.t, yaw=yaw, pitch=pitch,
                                roll=q.roll, fov=q.fov))
    if aim.world_anchors:
        if aim.world_context is None:
            raise ValueError(
                "world aim anchors need a world context (the "
                "gyro-integrated attitude they were measured in)")
        from steadycut.framing.subject_coords import apply_absolute_aim
        ctx = aim.world_context
        out, _covered = apply_absolute_aim(
            out, list(aim.world_anchors), ctx.t_stamps, ctx.q_w,
            time_offset=aim.world_start,
            gravity_up_world=ctx.gravity_up_world,
            gravity_body_transform=ctx.gravity_body_transform)
    return out
