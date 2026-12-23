"""Single entry point: filename + interval in, stabilized clip out.

Runs the full pipeline: camera gate -> framing -> sync -> gyro path + render ->
residual certificate -> optional bounded 2D pass. Every auto-discovered value
carries its fallback; refusals say what to do instead of failing silently.

A camera body seen for the first time is MEASURED, not assumed: its gyro axis
map is derived from the user's own footage by steadycut.calibration.discover
and stored in the user's registry (~/.config/steadycut/cameras.json), so a
fresh install works on first use and the measurement survives upgrades.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path
from time import perf_counter

import numpy as np


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Stabilized, framed clip from a 360 .insv file")
    ap.add_argument("source", nargs="?", default=None, help=".insv file "
                      "(or omitted with --job, which supplies it)")
    ap.add_argument("--start", type=float, default=None)
    ap.add_argument("--dur", type=float, default=None)
    ap.add_argument("--out", default=None, help="output mp4 (default: auto)")
    ap.add_argument("--tall", action="store_true",
                    help="9:16 vertical (default 4:3 landscape)")
    ap.add_argument("--framing", default="mtb", metavar="POLICY",
                    help="framing policy for this mount (default mtb: camera "
                         "on the rider's helmet, bar in the bottom of frame). "
                         "A policy decides where the subject sits and how the "
                         "pitch is derived; the camera profile decides what "
                         "the lens can do")
    ap.add_argument("--pitch", type=float, default=None,
                    help="manual framing pitch (skips the policy's measurement)")
    ap.add_argument("--no-2d", action="store_true",
                    help="skip the bounded 2D residual pass")
    ap.add_argument("--no-level", action="store_true",
                    help="skip gravity levelling (keep the raw mount roll)")
    ap.add_argument("--stitch", default="blend", choices=("blend", "legacy"),
                    help="sphere assembly. blend = two-pass + per-clip gain + "
                    "blue deflare (default): removes the seam's tone step and "
                    "blue cast (step 22->10 abs, fringe 35->19), ~4x legacy "
                    "warm / ~9x on a fresh window (tone fit). legacy = "
                    "single-pass dfisheye, fast opt-in with the hard seam + "
                    "rim-blue line")
    ap.add_argument("--preset", default="medium",
                    help="x264 preset for the final encode")
    ap.add_argument("--repair", action="store_true",
                    help="near-field double repair on stills (gated auto: "
                         "acts only with SIFT-confirmed displacement, else "
                         "cert-logs needs-eye)")
    ap.add_argument("--repair-spans", default=None, metavar="PATH",
                    help="explicit operator spans JSON "
                         "(rect/dx/seam, grid-probe measured) repaired "
                         "instead of auto detection")
    ap.add_argument("--camera", default=None, metavar="MODEL",
                    help="force the camera model when the container carries "
                         "no recognizable signature")
    ap.add_argument("--corner", type=float, default=None,
                    help="gyro correction corner frequency in Hz (policy "
                         "default when omitted: 0.15, 0.02 for ski): motion faster "
                         "than this is removed; lower is "
                         "steadier but lags the rider's look direction. The "
                         "default is measured: 0.15 beat 0.5 on every window "
                         "of a multi-clip validation, and 0.05 bought nothing "
                         "while costing the near field")
    ap.add_argument("--yaw-corner", type=float, default=None, metavar="HZ",
                    help="override the travel-policy yaw leash (default from "
                         "policy, 0.02 ski): lower holds a steadier downhill "
                         "direction, higher follows turns faster.")
    ap.add_argument("--image-only", action="store_true",
                    help="bounded 2D image stabilisation without telemetry: "
                         "no reframe, no gyro (for cameras with no embedded "
                         "IMU or pre-stabilised footage)")
    ap.add_argument("--yaw-bias", type=float, default=0.0, metavar="DEG",
                    help="constant yaw added to the framing path (manual "
                         "mount-travel offset: positive turns right). "
                         "Measured per recording by the mount calibration; "
                         "pass it here until the registry carries it.")
    ap.add_argument("--pitch-aim", type=float, default=None, metavar="DEG",
                    help="pitch aim against the stabilised trend: every "
                         "pitch slot is the stabilisation pitch "
                         "correction plus DEG, so the delivered pitch "
                         "holds DEG against the trend even as the raw "
                         "head pitch moves inside it. On a levelled "
                         "path (--level-vqf) the aim adds to the "
                         "levelled pitch instead (slot pitch = levelled "
                         "pitch + DEG, the number a pitch depression "
                         "of DEG would produce; the two stay mutually "
                         "exclusive). World-fixed tripod pitch, "
                         "frozen yaw trend.")
    ap.add_argument("--level-vqf", action=argparse.BooleanOptionalAction,
                    default=None,
                    help="time-varying roll leveling from offlineVQF "
                         "(gravity-leveling rev2: VQF-predicted body "
                         "gravity through the settled static formula, "
                         "innovation-frozen through turns). Default is "
                         "the framing policy's: on for mtb_travel, "
                         "ground, mtb and ski; "
                         "--no-level-vqf forces the static shift")
    ap.add_argument("--pitch-depression", type=float, default=None,
                    metavar="DEG",
                    help="constant elevation offset on the "
                         "gravity-levelled pitch from --level-vqf "
                         "(negative looks down, as for --pitch-aim; "
                         "the levelled pitch shifts by DEG instead of "
                         "being held absolute). Requires levelling "
                         "(--level-vqf, or a policy that levels by "
                         "default) and is mutually exclusive with "
                         "--pitch-aim.")
    ap.add_argument("--job", default=None, metavar="PATH",
                    help="clip-job envelope written by the GUI (versioned "
                         "JSON): supplies every optional flag by argparse "
                         "dest name. source/start/dur stay on argv and must "
                         "match the envelope, so a stale job refuses instead "
                         "of rendering the wrong window")
    ap.add_argument("--check", action="store_true",
                    help="validate the clip window (existence, duration, "
                         "frame-snapped bounds) and exit without rendering")
    ap.add_argument("--yaw-bias-track", default=None, metavar="JSON",
                    help="time-varying yaw bias [[t, deg], ...], lerped: "
                         "FOE-measured travel-in-lens anchors for windows "
                         "where the head spins faster than any leash can "
                         "follow (e.g. filming through a turn). Overrides "
                         "--yaw-bias where it covers.")
    ap.add_argument("--absolute-aim-track", default=None, metavar="JSON",
                    help="absolute aim [[t, yaw_deg, pitch_deg], ...] in "
                         "WORLD frame (subject tracking): WORLD is the "
                         "body frame at the first IMU sample, integrated "
                         "gyro-only over the whole file. The aim is "
                         "interpolated between anchors and the full "
                         "target rotation (roll 0 in WORLD) is composed "
                         "through the raw IMU attitude at each output "
                         "point (render sync offset), overriding "
                         "yaw/pitch/roll where covered on every base path "
                         "(legacy and travel-holder alike); the base "
                         "path serves outside coverage. Inside coverage "
                         "each point is gravity-levelled (pitch and roll "
                         "tilt from the accel median over the first "
                         "30 s of the file) and the static level shift "
                         "is skipped there")
    ap.add_argument("--hold", default=None, metavar="START:END",
                    help="manual fixed-view hold over START:END seconds "
                         "relative to --start: inside the segment the "
                         "delivered view is frozen at the mean "
                         "delivered view of its first second "
                         "(sign-aligned mean of the delivered rotation "
                         "over that first second; pinned renderer/gyro "
                         "composition), blending in and out over 1 s at "
                         "each bound; outside it the unheld path "
                         "serves unchanged. The hold gauge is fitted "
                         "per window at render time from this render's "
                         "own slots and gyro (registration stills at a "
                         "fixed internal recipe) and must pass fit, "
                         "coverage, excitation and closed-loop "
                         "validation gates or the render refuses "
                         "before encoding -- a stationary window with "
                         "anchor overlap is required. Segments under "
                         "10s refuse (coverage impossible); over 15s "
                         "warn (stderr + certificate) but are not "
                         "capped. Refuses with the aim tracks, with "
                         "--image-only, and with the 2D pass on "
                         "(pass --no-2d)")
    ap.add_argument("--subject-track", default=None, metavar="JSON",
                    help="subject track format v1 [{t, yaw, pitch, conf, "
                         "lost}, ...] in WORLD frame (see "
                         "--absolute-aim-track for WORLD): accepted samples "
                         "become the absolute aim anchors (same composition "
                         "and levelling); lost samples carry no anchor and "
                         "the aim interpolates between the bracketing "
                         "accepted anchors across a lost span, including "
                         "long spans -- hold-last gap policy is not "
                         "implemented. Written by the stride tracker "
                         "(framing.subject_tracker). Refused together with "
                         "--absolute-aim-track (one aim source).")
    return ap


def horizon_lock_enabled(aim_coverage, no_lock_env):
    """CLI horizon-lock gate: on only inside absolute-aim coverage.

    `aim_coverage` is the (first, last) interval on the pts clock
    or None when no absolute-aim/subject track ran; `no_lock_env`
    is the raw STEADYCUT_NO_HORIZON_LOCK value (any value other
    than "" or "0" opts out). No coverage -> lock off, whatever
    the env says: the correction may only act where an aim was
    actually applied (render.horizon_lock additionally requires
    the interval itself, tapered at its edges).
    """
    return aim_coverage is not None and not (no_lock_env
                                              and no_lock_env != "0")


def shift_lens_enabled(is_subject_track, aim_coverage, no_shift_env,
                       shift_env=""):
    """CLI shift-lens gate: off by default, including subject-track.

    Unlike horizon-lock (which serves any absolute-aim coverage),
    shift-lens was gated to --subject-track renders only. Serving does not
    request it by default: at a subject aim the crop
    centre is the subject, so the levelling buys no keystone
    correction there, while the off-centre canvas crop stretches
    delivered scale at the subject. The explicit enable path is
    the environment: `shift_env` is the raw STEADYCUT_SHIFT_LENS
    value (any value other than "" or "0" requests the shift for
    a subject-track render inside its aim coverage, where the
    20-degree cap in the planner bounds the stretch), and
    `no_shift_env` keeps its opt-out semantics on top: the raw
    STEADYCUT_NO_SHIFT_LENS value (any value other than "" or
    "0") vetoes the shift whatever the opt-in says. The
    render-level `shift_lens` parameter remains the explicit
    programmatic path. The POV/base path and the
    absolute-aim-track path never request it, so they render
    bit-identical.
    """
    opted_in = bool(shift_env and shift_env != "0")
    opted_out = bool(no_shift_env and no_shift_env != "0")
    return (bool(is_subject_track) and aim_coverage is not None
            and opted_in and not opted_out)


def _gravity_body_transform(axis_map):
    """Signed diagonal from tracker BODY to render-sphere BODY.

    The base path levels with `level.tilt_from_gravity`'s reading
    of the reordered accel, the pattern P = (-1, 1, 1) applied to
    (gx, gy, gz). The tracker frame `body_attitudes` integrates in
    reads the axis-map-signed pattern S = (pitch, yaw, roll signs).
    Both are applied to the same reordered accel components, so
    the per-point BODY transform carrying a tracker-frame up into
    the sphere-frame up the render composes against is, component
    by component, X_i = P_i * S_i (each factor is +-1, its own
    inverse): X @ (S * raw) == P * raw per sample. For the X4 axis
    map (S = (-1, -1, -1)) X = (1, -1, -1), a 180-degree flip about
    the pitch axis. Carrying the flip in the constant WORLD vector
    instead (the levelconv-pattern sourcing) does not work: the
    flip does not commute with the per-point attitude, so the
    world-expressed pattern vectors scatter under head motion and
    their median levels to a wandering horizon (measured numbers in
    `_coverage_gravity_up_world`).
    """
    signs = (axis_map.pitch[1], axis_map.yaw[1], axis_map.roll[1])
    pattern = (-1, 1, 1)
    return tuple(float(p * sg) for p, sg in zip(pattern, signs))


def _coverage_gravity_up_world(imu, axis_map, t_stamps, q_w, anchors,
                               start):
    """Gravity-up in tracker WORLD from accel in WORLD per sample.

    Each accel sample in the coverage window (anchor span, absolute
    media times, compared against `t_stamps` -- the shifted attitude
    stamps, not raw IMU times) is reordered to (gx, gy, gz) (the
    columns `level.tilt_from_gravity` reads), signed by the axis
    map, rotated to WORLD by that sample's own attitude, and the
    component-wise median over the window is the world up. Returns
    None (caller falls back to the signed first-30-s median) when
    the window holds no usable sample or the rotated vectors
    cancel (median norm < 0.5: rotating-head fixtures whose raw
    accel is constant in BODY by construction).

    Why signed sourcing plus a per-point reading transform, in
    audit measurements on X4 ski `.insv` files (subject windows;
    not reproduced by any test in this repo, and their
    windows/anchors differ from the env-gated roll gate's
    fixed-aim windows, hence the different p95 values): the validated base path
    (`measure_shift`/`apply_shift`) sits
    at a median gravity tilt of -1.6/+0.1 deg (p95 abs 13.1/9.8
    deg, file002/file006) against the levelconv-pattern up
    (per-sample, locally median-filtered over 2 s) -- that pattern
    is the sphere-frame up, so the reading
    transform above is pinned by the base path, not chosen to fit
    the subject path. Against that 2 s median-filtered reference,
    the delivered tilt is: signed
    sourcing with the per-point transform, p50 abs 2.0/2.5 deg and
    p95 abs 9.7/5.5 deg; levelconv-pattern WORLD sourcing, p50 abs
    10.7/6.4 deg and p95 abs 117/15 deg;
    raw (unsigned) sourcing, p50 abs 131/23 deg. The tightness gap
    is the reflection: the levelconv pattern is a reflection
    relative to the tracker frame, so its world vectors do not
    collapse under yaw/pitch motion (per-sample spreads measured
    17-42 deg) while the signed vectors do (the local-reference
    residuals above). The pitch-only synthetic gate cannot tell
    the two sourcings apart (pitch rotation commutes with the
    flip); the yaw+roll+pitch gate in `framing/tests` and the
    env-gated real-file gate can.
    """
    from steadycut.framing.subject_coords import body_dir_to_world_dir
    cols = [axis_map.pitch[0], axis_map.yaw[0], axis_map.roll[0]]
    signs = np.array([axis_map.pitch[1], axis_map.yaw[1],
                      axis_map.roll[1]], float)
    times = np.asarray(t_stamps, float)
    lo = anchors[0][0] + start
    hi = anchors[-1][0] + start
    sel = np.flatnonzero((times >= lo) & (times <= hi))
    if sel.size < 2:
        return None
    step = max(1, sel.size // 4000)
    sel = sel[::step]
    acc = np.asarray(imu.accel, float)[sel]
    if not np.all(np.isfinite(acc)):
        return None
    v = acc[:, cols] * signs
    n = np.linalg.norm(v, axis=1, keepdims=True)
    if not np.all(n > 0):
        return None
    v = v / n
    w = body_dir_to_world_dir(v, q_w[sel])
    med = np.median(w, axis=0)
    norm = float(np.linalg.norm(med))
    if norm < 0.5 or not np.isfinite(norm):
        return None
    return med / norm


def _world_aim_context(imu, axis_map, offset_ms, anchors, start):
    """World attitude + gravity sourcing for absolute-aim anchors.

    `anchors` are (t, yaw_deg, pitch_deg) on the pts clock. Returns
    the WorldAimContext the projection composes them through: the
    whole-file gyro attitude (`body_attitudes`, unchanged -- the
    subject world the anchors were measured in), the gravity-up in
    that world (coverage-window sourcing with the first-30-s
    fallback, exactly as the pts-level apply built it), and the
    body transform that reads it back in the sphere frame.
    """
    from steadycut.framing.aim import WorldAimContext
    from steadycut.framing.subject_coords import body_attitudes
    anchors = sorted((float(t), float(y), float(p)) for t, y, p in anchors)
    t_stamps, q_w = body_attitudes(imu.time_s, imu.gyro, axis_map,
                                   sync_offset_ms=offset_ms)
    times = np.asarray(imu.time_s, float)
    t0 = float(times[0])
    m = (times >= t0) & (times < t0 + 30.0)
    if not m.any():
        raise ValueError(
            "absolute aim track needs gravity levelling inside "
            "coverage but no accel sample was measured in the "
            "first 30 s of the file")
    g_median = np.median(np.asarray(imu.accel, float)[m], axis=0)
    if not np.all(np.isfinite(g_median)) or \
            float(np.linalg.norm(g_median)) <= 0.0:
        raise ValueError(
            "absolute aim track needs gravity levelling inside "
            "coverage but no accel sample was measured in the "
            "first 30 s of the file")
    cols = [axis_map.pitch[0], axis_map.yaw[0], axis_map.roll[0]]
    signs = np.array([axis_map.pitch[1], axis_map.yaw[1],
                      axis_map.roll[1]], float)
    gx, gy, gz = (float(g_median[c]) for c in cols)
    fallback_up = np.array([gx, gy, gz]) * signs
    fallback_up /= float(np.linalg.norm(fallback_up))
    gravity_up_world = _coverage_gravity_up_world(
        imu, axis_map, t_stamps, q_w, anchors, start)
    if gravity_up_world is None:
        gravity_up_world = fallback_up
    return WorldAimContext(
        t_stamps=t_stamps, q_w=q_w,
        gravity_up_world=gravity_up_world,
        gravity_body_transform=_gravity_body_transform(axis_map))


def _append_pred_up(pred_up_out, ctx, path_times, start):
    """Predicted-up series for a world context, on the pts clock.

    The same construction the absolute composition levels against,
    at every path time, for the pixel horizon lock.
    """
    from steadycut.framing.subject_coords import predicted_up_series
    _qt = np.array([t + start for t in path_times], float)
    pred_up_out.append((_qt - start, predicted_up_series(
        _qt, ctx.t_stamps, ctx.q_w, ctx.gravity_up_world,
        ctx.gravity_body_transform)))


def launch_gui(source: str | None = None,
               out: str | None = None) -> int:
    """Open the clip-picker GUI. Imported lazily so the CLI never needs Qt.

    The [gui] extra owns PySide6; without it this is a clean refusal
    naming the install, not a traceback. A source path opens with that
    media loaded.
    """
    try:
        from steadycut.gui.app import main as gui_main
    except ImportError:
        return refuse("the GUI needs the optional [gui] extra",
                      "pip install steadycut[gui], or launch steadycut-gui")
    argv: list[str] = []
    if source is not None:
        argv += [source]
        if out is not None:
            argv += ["--out", out]
    return gui_main(argv)


def refuse(msg: str, hint: str) -> int:
    print(f"REFUSE| {msg}\nREFUSE| {hint}")
    return 2


def publish(staged: Path, out: Path) -> None:
    """Put `staged` at `out`, replacing it, across filesystems too.

    `os.replace` cannot cross a filesystem boundary, and this CLI stages its
    work in the system temp directory while the footage and the output usually
    live on a data disk -- so a bare replace failed with EINVAL ("Invalid
    cross-device link") AFTER the clip was rendered, losing the certificate
    and the 2D pass on every run whose output was not under /tmp. When the
    rename cannot cross, copy the staged file beside the destination and
    rename there: the final hop is still a rename within the destination's own
    filesystem, so the destination is never written in place.
    """
    try:
        os.replace(staged, out)
        return
    except OSError:
        pass
    beside = out.with_name(out.name + ".part")
    shutil.copyfile(staged, beside)
    os.replace(beside, out)
    staged.unlink(missing_ok=True)


def measure_camera(source, start, ident, hint, tmp) -> dict:
    """Measure an unknown body's axis map, store it, and re-identify.

    The user's own footage is the only instrument that can supply a body's
    axis map, and a fresh install has none -- so this runs automatically the
    first time a camera is used instead of pointing the user at scripts. The
    result goes into the user's registry, so it happens once per body, and a
    failure says which windows were tried and what to do about it.
    """
    from steadycut.calibration.discover import discover_axis_map
    from steadycut.ingest.cameras.registry import identify, record_measured

    key = ident["measure_key"]
    print(f"CLI| {ident['model']} ({key}): {ident['reason']}")
    print("CLI| measuring this body's gyro axes from the file's own footage")
    got = discover_axis_map(source, start, workdir=tmp / "discover")
    for attempt in got.get("attempts", []):
        if "skipped" in attempt:
            print(f"CLI|   window {attempt['start']:.0f}s skipped: "
                  f"{attempt['skipped']}")
        else:
            print(f"CLI|   window {attempt['start']:.0f}s weakest |r| "
                  f"{attempt['strength']:.2f}")
    if not got["ok"]:
        return {"status": "refused",
                "reason": f"could not measure {ident['model']}: {got['reason']}",
                "action": got["action"]}
    axis_map = got["axis_map"]
    print("CLI| measured axis map " + "  ".join(
        f"{ch}=axis{col}{sign:+d}" for ch, (col, sign) in axis_map.items()))
    print(f"CLI|   stored in the camera registry")
    record_measured(key, model=ident.get("model"), fw=ident.get("fw"),
                    axis_map=axis_map,
                    measured={"source": str(source), "start": got["start"],
                              "fps": got["fps"], "frames": got["frames"],
                              "corr": got["corr"]},
                    note="measured from this body's own footage on first use")
    return identify(source, hint=hint)


def main(argv=None) -> int:
    from steadycut.core.pipeline import (
        ClipSpec, build_gyro_path, correlate, far_field_score,
        gyro_pitch_per_frame, hybrid_correct, measure_sync, plate_scale,
        render_constant, render_path, roll_score, stabilize_image_only,
        track_far)
    from steadycut.framing import ladder
    from steadycut.framing.policies import policy_for, policy_names
    from steadycut.ingest.cameras.registry import identify
    from steadycut.metrics.level import level_score

    a = build_parser().parse_args(argv)
    if a.job is not None:
        from steadycut.job import apply_envelope, load_envelope
        try:
            env = load_envelope(a.job)
        except ValueError as exc:
            return refuse(f"bad job envelope ({exc})",
                          "re-export the job from the GUI")
        try:
            apply_envelope(a, env, argv if argv is not None else sys.argv[1:])
        except ValueError as exc:
            return refuse(str(exc), "re-export the job from the GUI")
    # Levelling is policy-owned by default: no explicit flag (argv or
    # envelope) means follow the framing policy. Resolved here, before
    # the depression gate below, so a policy that levels by default
    # also satisfies --pitch-depression.
    _level_from_policy = False
    if a.level_vqf is None:
        _pol = policy_for(a.framing)
        a.level_vqf = bool(_pol is not None
                           and getattr(_pol, "level_vqf", False))
        _level_from_policy = a.level_vqf
    if a.pitch_depression is not None and a.pitch_aim is not None:
        return refuse("--pitch-depression and --pitch-aim are mutually "
                      "exclusive",
                      "pass --level-vqf --pitch-depression DEG alone, "
                      "or --pitch-aim DEG alone")
    if a.pitch_depression is not None and not a.level_vqf:
        return refuse("--pitch-depression needs --level-vqf",
                      "add --level-vqf: the depression is a constant "
                      "offset on the gravity-levelled pitch")
    if (a.job is None and a.source is None and a.start is None
            and a.dur is None and not a.check):
        # Bare `steadycut`: no window, no job, nothing to validate --
        # open the clip picker instead of refusing.
        return launch_gui()
    if a.source is not None and a.start is None and a.dur is None \
            and a.job is None and not a.check:
        # Source but no window: open the picker on that media instead of
        # refusing -- finding the timestamps IS the GUI's job.
        return launch_gui(a.source, a.out)
    if (a.source is not None and (a.start is None) != (a.dur is None)
            and a.job is None and not a.check):
        return refuse("need both --start and --dur (or neither, "
                      "to open the GUI picker)",
                      "steadycut SOURCE --start S --dur D [--out clip.mp4]")
    if a.source is None or a.start is None or a.dur is None:
        return refuse("need source --start --dur (or a --job envelope "
                      "supplying them)",
                      "steadycut SOURCE --start S --dur D [--out clip.mp4]")
    # The manual hold segment is validated with the window, before any
    # camera work: a malformed or out-of-window segment refuses here
    # instead of after the sync spend. The long-hold warning also
    # lands here (stderr + certificate below); the segment itself is
    # not capped.
    hold_window = None
    if a.hold is not None:
        from steadycut.stabilization.hold import (
            HOLD_MIN_S, HOLD_WARN_S, hold_warns, parse_hold,
            validate_hold_length, validate_hold_window)
        try:
            hold_window = validate_hold_window(parse_hold(a.hold), a.dur)
        except ValueError as exc:
            return refuse(str(exc),
                          "pass --hold START:END with 0 <= START < END "
                          f"<= --dur ({a.dur:g}s), e.g. --hold 3:15")
        if a.image_only:
            return refuse("--hold needs the gyro path",
                          "drop --image-only or --hold: the hold freezes "
                          "the gyro-delivered view")
        if a.subject_track or a.absolute_aim_track:
            return refuse("--hold conflicts with the aim tracks",
                          "pass --hold alone, or the track alone: both "
                          "replace the slots inside their spans")
        if not a.no_2d:
            return refuse("--hold refuses the 2D pass in v1",
                          "pass --no-2d with --hold: the 2D pass is "
                          "unmeasured on a held view")
        try:
            validate_hold_length(hold_window)
        except ValueError as exc:
            return refuse(str(exc),
                          f"pass a hold segment of at least {HOLD_MIN_S:g}s "
                          "(coverage gates cannot be met below that)")
        if hold_warns(hold_window):
            print(f"CLI| WARN hold segment {hold_window[1] - hold_window[0]:g}s "
                  f"exceeds {HOLD_WARN_S:g}s: the closed-loop gate "
                  "validates the freeze only at sampled times inside "
                  "the segment and gyro bias over minutes is "
                  "unbounded -- the anchor stays frozen, the framing "
                  "may drift with it", file=sys.stderr)
    if a.check:
        from steadycut.job import check_window
        ok, reason = check_window(a.source, a.start, a.dur)
        print(f"CLI| check {'ok' if ok else 'REFUSED'}: {reason}")
        return 0 if ok else 2
    tmp = Path(tempfile.mkdtemp(prefix="steadycut-cli-"))
    cert: dict = {"source": str(a.source), "start": a.start, "dur": a.dur}

    # 1. camera gate: identify, then load the profile. A body with no stored
    #    measurement is measured HERE from the user's own footage and the
    #    result is stored in the user's registry, so first use is automatic.
    #    Refusals name the next step; a profile is never guessed.
    ident = identify(a.source, hint=a.camera)
    if ident["status"] == "needs_measure":
        ident = measure_camera(a.source, a.start, ident, a.camera, tmp)
    if ident["status"] != "ok":
        return refuse(ident["reason"], ident["action"])
    profile = ident["profile"]
    cert["camera"] = {"via": ident["via"], "model": ident["model"],
                      "serial": ident.get("serial"),
                      "capabilities": sorted(profile.capabilities)}
    if profile.axis_map is not None:
        cert["camera"]["axis_map"] = {ch: list(v) for ch, v in
                                      profile.axis_map.__dict__.items()}
    print(f"CLI| camera {ident['model']} via {ident['via']} "
          f"({'+'.join(sorted(profile.capabilities)) or 'no capabilities'})")

    # 1b. image-only mode: the bounded 2D pass IS the stabiliser. Used for
    #     cameras with no embedded IMU and for pre-stabilised footage.
    if a.image_only:
        from steadycut.job import OutputLocked, claim_out
        out = (Path(a.out) if a.out
               else Path(f"clip_{int(a.start)}s_imageonly.mp4"))
        try:
            with claim_out(out) as staged:
                res = stabilize_image_only(a.source, staged, a.start, a.dur,
                                           preset=a.preset)
                publish(staged, out)
        except OutputLocked as exc:
            return refuse(str(exc), "wait for the other render to finish, "
                                    "or pick another --out")
        except Exception as exc:
            return refuse(f"image-only pass failed ({exc})", "no clip claimed")
        cert["image_only"] = {"raw_bounce": res["raw_bounce"],
                              "corrected_bounce": res["corrected_bounce"],
                              "kept": res.get("kept", "corrected"),
                              "inliers_med": res["inliers_med"]}
        print(f"CLI| image-only far bounce raw {res['raw_bounce']:.2f} -> "
              f"corrected {res['corrected_bounce']:.2f}")
        if res.get("kept") == "raw":
            # The pass did not beat raw on this window, so the raw cut is what
            # was delivered. Measured: that is 9 of 9 windows on real trail
            # footage, so the common case, not an edge case.
            print(f"CLI| 2D pass did not beat raw; delivering the raw cut")
        cert_path = out.with_suffix(".cert.json")
        cert_path.write_text(json.dumps(cert, indent=1, default=str))
        print(f"CLI| certificate {cert_path}")
        return 0

    # 1c. capability gates for the gyro/reframe path.
    if "gyro_stabilize" not in profile.capabilities:
        return refuse(f"{profile.model} carries no usable embedded IMU here",
                      "use --image-only (bounded 2D stabilisation), or supply "
                      "external telemetry (plan milestone E)")
    if profile.prestabilized_default:
        return refuse(f"{profile.model} bakes stabilisation into the file by "
                      "default",
                      "re-record with in-camera stabilisation OFF, or use "
                      "--image-only")
    if profile.axis_map is None:
        return refuse(f"{profile.model} has no measured axis map for this body",
                      "the measurement is automatic: re-run on a section where "
                      "the camera is moving and shaking, so the axes can be "
                      "correlated against image motion")

    fov = profile.max_useful_hfov["9:16" if a.tall else "4:3"]
    size = (540, 960) if a.tall else (960, 720)

    # 2. framing, by the policy for this mount. The policy owns the criterion
    #    and the way the pitch is derived; --pitch overrides both.
    policy = policy_for(a.framing)
    # Stage timings stay as a permanent profile side effect: each mark
    # prints the wall time of the stage that just finished, so the next
    # long render reports where it went without a profiler attached.
    _t_mark = [perf_counter()]
    _timing = {}
    def _mark(stage):
        now = perf_counter()
        _timing[stage] = round(now - _t_mark[0], 1)
        _t_mark[0] = now
        print(f"CLI| time {stage} {_timing[stage]:.1f}s")
    if policy is None:
        return refuse(f"no framing policy named {a.framing!r}",
                      f"known policies: {', '.join(policy_names())}")
    # A profile stores the pitch measured for THIS recording. When one is there
    # the sweep is unnecessary; when it is absent or stale, behave as before.
    from steadycut.core.profiles import load_for   # local: the CLI is the caller

    stored = load_for(a.source)
    if a.pitch is not None:
        pitch = a.pitch
        cert["framing"] = {"pitch": pitch, "manual": True,
                           "policy": policy.name, "mount": policy.mount}
    elif stored is not None and stored.pitch is not None:
        pitch = stored.pitch
        cert["framing"] = {"pitch": pitch, "manual": False, "stored": True,
                           "policy": policy.name, "mount": policy.mount,
                           "quality": stored.quality()}
    elif policy.search is not None:
        # A policy's search is normally a fixed PitchSearch, but one whose
        # criterion needs something per RECORDING -- a fitted ground cue -- is
        # registered as a factory taking the source. Resolve it here, once the
        # source is known, and fall back to gravity when the factory returns
        # nothing: a cue that was never fitted is a missing input, but a
        # level view is still better than no video.
        search = policy.search(a.source) if callable(policy.search) else policy.search
        if search is None:
            pitch, info = ladder.gravity_fallback(a.source, a.start, profile)
            if pitch is None:
                return refuse(f"{policy.name} needs something fitted to THIS "
                              f"recording and there is none; gravity fallback "
                              f"also unusable ({info.get('reason')})",
                              policy.hint)
            cert["framing"] = {"pitch": pitch, "manual": False,
                               "policy": policy.name, "mount": policy.mount,
                               "note": (f"{policy.name} has no fitted cue "
                                        f"for this recording"),
                               **info}
        else:
            try:
                pitch, info = ladder.solve(a.source, a.start, search,
                                           workdir=tmp / "framing")
            except Exception as exc:
                pitch, info = None, {
                    "usable": False,
                    "reason": f"{policy.name} framing failed ({exc})"}
            if pitch is None or not info.get("usable", False):
                ladder_reason = info.get("reason") or policy.name
                pitch, info = ladder.gravity_fallback(a.source, a.start,
                                                      profile)
                if pitch is None:
                    return refuse(f"{ladder_reason}; gravity fallback also "
                                  f"unusable ({info.get('reason')})",
                                  policy.hint)
            cert["framing"] = {"pitch": pitch, "manual": False,
                               "policy": policy.name, "mount": policy.mount,
                               **info}
    elif policy.pitch is not None:
        pitch = policy.pitch
        cert["framing"] = {"pitch": pitch, "manual": False,
                           "policy": policy.name, "mount": policy.mount,
                           "note": "policy fixed pitch"}
    else:
        return refuse(f"{policy.name} has neither a pitch nor a way to "
                      "measure one", policy.hint)
    print(f"CLI| framing pitch {pitch:.1f} "
          f"(policy {policy.name}, mount {policy.mount}, "
          f"follows {policy.follows})")
    _mark("framing")
    corner = a.corner if a.corner is not None else policy.corner_hz or 0.15
    if corner != 0.15 or policy.corner_hz is not None:
        print(f"CLI| corner {corner} Hz"
              + (" (policy default)" if a.corner is None else ""))
    from steadycut.render.stitch import StitchSpec
    stitch = StitchSpec(method=a.stitch)
    fresh_fit = None
    rim_onsets = {}  # per-body measured onsets behind seam_bias_deg
    if a.stitch == "blend":
        import dataclasses
        # Per-recording optics: serial -> profile -> spec. No serial (model
        # fallback, missing trailer) serves the model nominal pair and
        # says so -- optics are never shared across bodies.
        serial = ident.get("serial")
        serial_known = (ident.get("via") == "trailer" and bool(serial)
                        and serial != "missing")
        if serial_known:
            from steadycut.render.optics_select import select_optics
            prof, fresh_fit = select_optics(
                a.source, serial, ident.get("fw"), serial_known)
            if prof.get("fov_a") and prof.get("fov_b"):
                stitch = dataclasses.replace(
                    stitch, lens_fov_a=float(prof["fov_a"]),
                    lens_fov_b=float(prof["fov_b"]),
                    optics_id=prof.get("id"),
                    fov_source=prof.get("fov_source"),
                    superseded_optics=tuple(
                        prof.get("superseded_optics") or ()))
            if prof.get("deflare_poly"):
                stitch = dataclasses.replace(
                    stitch, deflare_poly=tuple(prof["deflare_poly"]))
            # Fitted B clocking / yaw deltas are per-body profile data:
            # the served profile's values apply to this body only. A
            # profile without them serves the 0.0 defaults -- never a
            # guess borrowed from another body.
            roll_b = prof.get("roll_b_deg")
            if roll_b:
                stitch = dataclasses.replace(
                    stitch, roll_b_deg=float(roll_b))
            yaw_b = prof.get("yaw_b_deg")
            if yaw_b:
                stitch = dataclasses.replace(
                    stitch, yaw_b_deg=float(yaw_b))
            # Seam bias is DERIVED per body from the profile's
            # measured rim onsets (rim_onset_a_deg/rim_onset_b_deg)
            # and served FOV pair -- generic code, per-body profile
            # data. A profile without onsets derives 0.0 (unbiased
            # seams, no harm); an empty clean window also derives
            # 0.0. A stored seam_bias_deg field is never trusted:
            # the derivation recomputes from onsets so the served
            # bias stays auditable from its inputs.
            from steadycut.render.optics_select import derive_seam_bias
            seam_bias = derive_seam_bias(prof, ramp_deg=stitch.ramp_deg)
            for _k in ("rim_onset_a_deg", "rim_onset_b_deg"):
                if prof.get(_k) is not None:
                    rim_onsets[_k] = float(prof[_k])
            if seam_bias:
                stitch = dataclasses.replace(
                    stitch, seam_bias_deg=float(seam_bias))
            optics_name = (prof.get("id") or prof.get("fov_source")
                           or "fresh fit")
            print(f"CLI| optics {optics_name} (fresh={fresh_fit})")
        else:
            print("CLI| optics: no body serial, model nominal pair "
                  "(no registry)")
    cert["optics"] = {"id": stitch.optics_id, "fresh_fit": fresh_fit,
                      "roll_b_deg": float(getattr(stitch, "roll_b_deg",
                                                  0.0)),
                      "yaw_b_deg": float(getattr(stitch, "yaw_b_deg",
                                                 0.0)),
                      "seam_bias_deg": float(getattr(
                          stitch, "seam_bias_deg", 0.0)),
                      **rim_onsets,
                      "lens_fov_a": float(stitch.lens_fov_a),
                      "lens_fov_b": float(stitch.lens_fov_b),
                      # Absent fov_source = the spec's model nominal
                      # defaults served without selection (no serial /
                      # legacy).
                      "fov_source": getattr(stitch, "fov_source", None)
                      or "model-fallback",
                      # Every other stored registry id beside the
                      # served fitted profile; [] on non-fitted paths.
                      "superseded_optics": list(
                          getattr(stitch, "superseded_optics", ()) or ())}
    cert["leveling"] = {"applied": False, "reason": "legacy or unmeasured"}
    cert["seam"] = {"mode": "meridian", "reason": "legacy or unrouted"}
    if a.stitch == "blend":
        # Route first: the Viterbi seam avoids near-field content the blend
        # cannot absorb (37 px trunk ghost vs 24 px overlap — flow has no
        # co-occurrence there). Static per window; failures fall back to
        # meridian with a cert note, never break the render.
        try:
            from steadycut.render.seam_route import route_both
            from steadycut.render.stitch import (save_polylines,
                                                 sphere_still)
            cv2 = __import__("cv2")
            eqdir = tmp / "equirects"
            rstill = sphere_still(a.source, stitch, a.start,
                                  keep_equirects_dir=eqdir,
                                  repair=a.repair,
                                  spans=a.repair_spans)
            eqA = cv2.imread(str(eqdir / "eqA.png"))
            eqB = cv2.imread(str(eqdir / "eqB.png"))
            W = eqA.shape[1]
            Bal = eqB  # same sphere coords: v360 yaw rotates the output
            # image (measured: same lens at yaw180 lands exactly -1024 px,
            # score 1.0), so lens0@yaw0 and lens1@yaw180 share coordinates.
            # Rolling by half width compares OPPOSITE globe sides (that bug
            # fed the router garbage cost and hid the double at thumbnail
            # res while full-res still doubled).
            polys = route_both(eqA, Bal, seams=(512, 1536), halfw=48,
                               width=W, fov_a=stitch.lens_fov_a,
                               fov_b=stitch.lens_fov_b)
            dev = {str(s): round(float(np.abs(p - s).max()), 1)
                   for s, p in polys.items()}
            stitch = dataclasses.replace(stitch, seam="routed",
                                         seam_path=str(save_polylines(polys)))
            cert["seam"] = {"mode": "routed", "max_dev_px": dev,
                            "bias_deg": float(getattr(
                                stitch, "seam_bias_deg", 0.0))}
            print(f"CLI| seam routed dev={dev}")
        except Exception as exc:
            cert["seam"] = {"mode": "meridian",
                            "reason": f"routing failed: {exc}"}
            print(f"CLI| seam meridian ({exc})")
            eqdir = None
        # Seam softener: one merged still at the window start, step measured,
        # correction frames onto the spec (cut leveling). Refusals ride the cert.
        # Reuses the routing block's still+equirects when present (same
        # window start, same pixels — no second render).
        try:
            from steadycut.render.stitch import (leveling_frames,
                                                 load_polylines,
                                                 sphere_still,
                                                 video_step_probe)
            from steadycut.render.sphere_maps import blend_weight
            if eqdir is None or not (eqdir / "eqA.png").exists():
                eqdir = tmp / "equirects"
                still = sphere_still(a.source, stitch, a.start,
                                     keep_equirects_dir=eqdir,
                                     repair=a.repair,
                                     spans=a.repair_spans)
            else:
                still = rstill
            # V2 = B2-video (3,8] branch: fit tone at the delivery window
            # start (not mid-window) so the bake and this measurement
            # share one cached fit; then measure the step on the
            # POST-LOBE applied frame. Order: tone-fit -> measure ->
            # level -> bake. STEP_LIMIT unchanged. On tone failure the
            # probe falls back to the uncorrected frame with a note.
            tone = None
            try:
                from steadycut.render.stitch import (
                    measure_gain, tone_fields, tone_fit_seam_label)
                gain_blend = measure_gain(a.source, float(a.start))
                tone, tone_info = tone_fields(a.source, stitch,
                                              gain_blend, float(a.start))
                _sb = float(getattr(stitch, "seam_bias_deg", 0.0))
                cert["tone"] = {"t_rep": float(a.start), "info": tone_info,
                                "fit_seam": tone_fit_seam_label(_sb)}
            except Exception as exc:
                cert["tone"] = {"t_rep": None,
                                "reason": f"tone fit failed: {exc}"}
            # d1: measure the step on the applied single-band video frame
            # at the delivered seam (routed polyline when routed), not on
            # the multiband still at the meridian. STEP_LIMIT unchanged.
            # Falls back to the meridian multiband measurement with a cert
            # note when the probe cannot run. The per-row step rides the
            # cert only (step_per_row_dn below): leveling_frames still
            # consumes the pooled steps, so the refusal gate and applied
            # behavior are unchanged until the leveling field is
            # re-verified per seam.
            steps_per_row = None
            try:
                cv2 = __import__("cv2")
                polys = None
                _bias = getattr(stitch, "seam_bias_deg", 0.0)
                plateau = (10, 40)
                probe_seams = (512, 1536)
                if (getattr(stitch, "seam", "meridian") == "routed"
                        and stitch.seam_path):
                    from steadycut.render.sphere_maps import (
                        offset_polylines)
                    polys = offset_polylines(
                        load_polylines(stitch.seam_path), _bias, 2048)
                if _bias:
                    # Biased probe: serving ramp (not route_weight's
                    # 46 px stills carrier) and an onset-derived
                    # plateau. The historical (10, 40) window would
                    # reach into the rising lens's rim fringe at the
                    # biased seam and measure fringe blue as a tone
                    # step (leveling then refuses). No safe window
                    # (bias at a limit) raises here, and the fallback
                    # below then refuses under bias (never measures
                    # at the unbiased seams) rather than measuring
                    # fringe.
                    from steadycut.render.stitch import (
                        probe_plateau_for_bias)
                    plateau = probe_plateau_for_bias(
                        stitch.lens_fov_a, stitch.lens_fov_b, _bias,
                        ramp_deg=stitch.ramp_deg,
                        onset_a=rim_onsets.get("rim_onset_a_deg"),
                        onset_b=rim_onsets.get("rim_onset_b_deg"))
                    if plateau is None:
                        raise ValueError(
                            "no fringe-safe leveling plateau for seam "
                            f"bias {_bias:g} deg")
                    from steadycut.render.sphere_maps import (
                        routed_weight, seam_bias_px)
                    polys_raw = load_polylines(stitch.seam_path) \
                        if stitch.seam_path else None
                    wgt, _ = routed_weight(
                        2048, 1024, stitch.ramp_deg, stitch.lens_fov_a,
                        stitch.lens_fov_b, polylines=polys_raw,
                        seam_bias_deg=_bias)
                    if not polys:
                        _px = seam_bias_px(_bias, 2048)
                        probe_seams = (512 + _px, 1536 - _px)
                else:
                    wgt, _ = blend_weight(2048, 1024, stitch.ramp_deg,
                                          stitch.lens_fov_a,
                                          stitch.lens_fov_b,
                                          seam_bias_deg=_bias)
                    if polys:
                        from steadycut.render.seam_route import route_weight
                        wgt = route_weight(polys, wgt)
                eqA = cv2.imread(str(eqdir / "eqA.png")).astype(np.float32)
                eqB = cv2.imread(str(eqdir / "eqB.png")).astype(np.float32)
                if tone is not None:
                    # Mirror the filtergraph: A + posA - negA per lens.
                    tA, tAn, tB, tBn = (
                        cv2.imread(str(p),
                                   cv2.IMREAD_UNCHANGED).astype(np.float32)
                        for p in tone)
                    eqA = np.clip(eqA + tA - tAn, 0, 255)
                    eqB = np.clip(eqB + tB - tBn, 0, 255)
                    smeared_tone = "post-lobe"
                else:
                    smeared_tone = "pre-lobe(tone-failed)"
                steps, _merged, steps_per_row = video_step_probe(
                    eqA.astype(np.uint8), eqB.astype(np.uint8), wgt,
                    seams=probe_seams, polylines=polys, plateau=plateau)
                smeared = (f"video-singleband/{smeared_tone}/routed"
                           if polys else
                           f"video-singleband/{smeared_tone}/meridian")
                if _bias:
                    smeared += f"/plateau{plateau}"
            except Exception as exc:
                # Meridian-still fallback (bias 0 only): under a
                # nonzero seam bias it would measure/feather at
                # the unbiased seams, so leveling_fallback_steps
                # refuses loudly and the outer handler records
                # leveling not applied -- never a wrong-seam paint.
                from steadycut.render.stitch import (
                    leveling_fallback_steps, measure_step_per_row)
                steps = leveling_fallback_steps(
                    still, seam_bias_deg=float(getattr(
                        stitch, "seam_bias_deg", 0.0)))
                try:
                    steps_per_row = measure_step_per_row(still)
                except Exception as per_row_exc:
                    steps_per_row = None
                    print(f"CLI| WARNING per-row probe (fallback) "
                          f"failed ({per_row_exc}); pooled step "
                          f"unchanged")
                smeared = f"multiband-meridian-fallback ({exc})"
            pp, nn, lcert = leveling_frames(stitch, steps)
            if pp is not None:
                stitch = dataclasses.replace(stitch, leveling=(pp, nn))
            cert["leveling"] = lcert
            cert["leveling"]["measured_on"] = smeared
            if steps_per_row is not None:
                present = {str(k): v for k, v in steps_per_row.items()
                           if v is not None}
                if present:
                    cert["leveling"]["step_per_row_dn"] = present
            print(f"CLI| leveling applied={lcert['applied']} "
                  f"worst={max(abs(v) for s in steps.values() for v in s):.1f} DN")
        except Exception as exc:
            cert["leveling"] = {"applied": False,
                                "reason": f"measurement failed: {exc}"}
            print(f"CLI| leveling skipped ({exc})")
            eqdir = None
        # Flow delta folded into the same bake blends:
        # static per window, confidence-gated, failures skip silently.
        cert["flow"] = {"applied": False, "reason": "unmeasured"}
        if eqdir is not None and (eqdir / "eqA.png").exists():
            try:
                from steadycut.render.corridor_flow import (
                    compose_corrected_B, corridor_pair, flow_confidence,
                    flow_strip, joint_valid_strip)
                from steadycut.render.stitch import sphere_delta_to_lens
                cv2 = __import__("cv2")
                eqA = cv2.imread(str(eqdir / "eqA.png"))
                eqB = cv2.imread(str(eqdir / "eqB.png"))
                acc_pos, acc_neg, cov = [], [], {}
                for seam in (512, 1536):
                    sA, sB, _ = corridor_pair(eqA, eqB, seam, 48)
                    flow = flow_strip(sA, sB)
                    valid = joint_valid_strip(seam, 48, stitch.lens_fov_a,
                                              stitch.lens_fov_b)
                    conf = flow_confidence(sA, sB, flow, valid=valid)
                    cov[str(seam)] = round(float(((conf > 0.5)
                                                  & valid).mean()), 4)
                    Bc = compose_corrected_B(eqB, seam, 48, flow, conf)
                    delta = (Bc.astype(np.float32)
                             - eqB.astype(np.float32))
                    fp, fn = sphere_delta_to_lens(stitch, delta)
                    acc_pos.append(cv2.imread(str(fp)).astype(float))
                    acc_neg.append(cv2.imread(str(fn)).astype(float))
                P = np.clip(sum(acc_pos), 0, 255)
                N = np.clip(sum(acc_neg), 0, 255)
                if stitch.leveling is not None:
                    P = np.clip(P + cv2.imread(
                        str(stitch.leveling[0])).astype(float), 0, 255)
                    N = np.clip(N + cv2.imread(
                        str(stitch.leveling[1])).astype(float), 0, 255)
                cv2.imwrite(str(eqdir / "flow_pos.png"), P.astype(np.uint8))
                cv2.imwrite(str(eqdir / "flow_neg.png"), N.astype(np.uint8))
                stitch = dataclasses.replace(
                    stitch, leveling=(eqdir / "flow_pos.png",
                                      eqdir / "flow_neg.png"))
                cert["flow"] = {"applied": True, "coverage": cov}
                print(f"CLI| flow applied=True coverage={cov}")
            except Exception as exc:
                cert["flow"] = {"applied": False,
                                "reason": f"flow skipped: {exc}"}
                print(f"CLI| flow skipped ({exc})")
    spec = ClipSpec(source=a.source, start=a.start, duration=a.dur,
                    framing_pitch=pitch, fov=fov, size=size, profile=profile,
                    stitch=stitch)
    _mark("stitch_setup")

    # 3. sync (same window; validated by residual later, not by a 2nd window).
    # Strided tracking REVERTED to 1: on the woods window stride 5 moves
    # the weighted peak -60 -> -70 ms and halves it (r -0.79 -> -0.50),
    # worse than stride 1 unweighted (-70, -0.54). The stride changes the
    # inlier distribution the weights are built on; the 5x matcher saving
    # is not worth a degraded estimator. Stride stays available via
    # track_stride for fast scans, never for serving.
    sync = measure_sync(spec, workdir=tmp / "sync", track_stride=1)
    # The threshold rides with the estimator (4/sqrt(n) of the scan): a fixed
    # 0.5 discarded a real -100 ms offset on a 26 s rock-garden scan
    # (r=-0.37, t~11) and the render doubled the wheel shake.
    if abs(sync.r_best) < sync.r_thresh:
        print(f"CLI| WARN weak sync r={sync.r_best:+.2f} "
              f"(thresh {sync.r_thresh:.2f}): zero offset")
        offset_ms, sync_used = 0.0, False
    else:
        offset_ms, sync_used = -sync.lag_ms, True
    cert["sync"] = {"lag_ms": sync.lag_ms, "r": sync.r_best,
                    "r_thresh": sync.r_thresh,
                    "offset_applied": offset_ms, "used": sync_used}
    print(f"CLI| sync lag {sync.lag_ms:.0f}ms r={sync.r_best:+.2f} "
          f"-> offset {offset_ms:+.0f}ms")
    _mark("sync")

    # 4. gyro path + gravity levelling + render. Levelling runs inside
    # the path builder (the static roll offset the relative gyro path
    # cannot see, or the VQF backend when requested); measured from
    # the accel median over the clip start, which holds for tens of
    # minutes (drift_check: gyro vs gravity ~2 deg over 25 min).
    # Travel policies put yaw on its own leash (the ski policy's measured
    # 0.02 Hz): sustained turns pass, look-arounds do not. Gaze policies pass
    # no leash and keep the legacy single-tau path bit for bit.
    yaw_corner = a.yaw_corner if a.yaw_corner is not None \
        else policy.yaw_corner_hz
    if yaw_corner is not None:
        print(f"CLI| travel yaw leash {yaw_corner} Hz (policy {policy.name})")
    yaw_adaptive = getattr(policy, "yaw_adaptive_hz", None)
    if a.yaw_corner is not None:
        # explicit leash override takes control: no adaptive switching
        yaw_adaptive = None
    if yaw_adaptive:
        print(f"CLI| adaptive yaw leash {yaw_adaptive} Hz in turns")
    pitch_tau = getattr(policy, "pitch_tau_s", None)
    if pitch_tau is not None:
        print(f"CLI| travel-holder pitch leash {pitch_tau:.1f}s "
              f"(policy {policy.name})")
    if _level_from_policy:
        print(f"CLI| vqf level on by default (policy {policy.name})")
    out = Path(a.out) if a.out else Path(f"clip_{int(a.start)}s.mp4")
    from steadycut.job import OutputLocked, claim_out
    try:
        path_info: dict = {}
        stab_path = build_gyro_path(spec, stamp_offset_ms=offset_ms,
                              corner_hz=corner, yaw_corner_hz=yaw_corner,
                              yaw_adaptive_hz=yaw_adaptive,
                              pitch_tau_s=pitch_tau, out_info=path_info,
                              level_vqf=a.level_vqf,
                              static_level=not a.no_level)
        # Framing lands on one Aim; the slots are composed once,
        # after every aim source below has landed on it. The Aim
        # pitch field merges the framing pitch and any depression
        # (on a levelled path the framing base is zero and only the
        # depression offset rides the levelled pitch); a pitch aim
        # composes its constant against the stabilisation pitch in
        # projection instead of overwriting the slot. See
        # framing.aim for the semantics.
        import dataclasses
        from steadycut.framing.aim import build_aim, compose
        aim = build_aim(stab_path, spec.framing_pitch,
                        yaw_bias=a.yaw_bias, pitch_aim=a.pitch_aim,
                        pitch_depression=a.pitch_depression)
        if "world_path" in path_info:
            cert["world_path"] = path_info["world_path"]
            wp = path_info["world_path"]
            if "refused" in wp:
                print(f"CLI| world path REFUSED ({wp['refused']}): "
                      f"legacy path served")
            else:
                print(f"CLI| world path gate median {wp['gate_med_deg']:.1f}deg, "
                      f"holder {wp['holder_seconds']:.0f}s "
                      f"over {wp['holder_runs']}")
        if a.yaw_bias:
            cert["yaw_bias_deg"] = a.yaw_bias
            print(f"CLI| yaw bias {a.yaw_bias:+.1f}deg (mount-travel)")
        # Levelling ran inside the path builder; record here what it
        # reported. The certificate shapes and lines are unchanged.
        _lv_vqf = path_info.get("level_vqf") if a.level_vqf else None
        if _lv_vqf is not None:
            li = _lv_vqf["info"]
            if not _lv_vqf.get("applied"):
                cert["level_vqf"] = {
                    k: round(v, 3) for k, v in li.items()
                    if isinstance(v, (int, float))
                    and not isinstance(v, bool)}
                cert["level_vqf"]["applied"] = False
                cert["level_vqf"]["reason"] = li["refused"]
                print(f"CLI| vqf level REFUSED ({li['refused']})")
                if a.pitch_depression is not None:
                    cert["pitch_depression_dropped"] = True
                    print("CLI| pitch depression ignored (vqf refused)")
            else:
                roll_mode = _lv_vqf["roll_mode"]
                cert["level_vqf"] = {
                    k: round(v, 3) for k, v in li.items()
                    if isinstance(v, (int, float))
                    and not isinstance(v, bool)}
                cert["level_vqf"]["applied"] = True
                cert["level_vqf"]["roll_mode"] = roll_mode
                cert["level_vqf"]["static_skipped"] = True
                # Degraded ships applied; the flag is present in the
                # certificate only when the leveller set it.
                if li.get("degraded"):
                    cert["level_vqf"]["degraded"] = True
                if a.pitch_depression is not None:
                    cert["pitch_depression_deg"] = float(
                        a.pitch_depression)
                print(f"CLI| vqf level p95 {li['shift_p95']:+.1f}deg "
                      f"turn_frac {li['turn_frac']:.2f} roll {roll_mode}")
                if li.get("degraded"):
                    print("CLI| vqf level degraded: constant hold "
                          "through unbridged turns")
                if a.pitch_depression is not None:
                    print(f"CLI| pitch depression "
                          f"{float(a.pitch_depression):+.1f}deg "
                          f"(constant offset on the levelled pitch)")
        if a.pitch_aim is not None:
            cert["pitch_aim_deg"] = a.pitch_aim
            print(f"CLI| pitch aim {a.pitch_aim:+.1f}deg "
                  f"(against the stabilised trend)")
        if a.yaw_bias_track:
            from steadycut.framing.aim import yaw_bias_track_offsets
            with open(a.yaw_bias_track) as _fh:
                _yaw_rows = json.load(_fh)
            aim = dataclasses.replace(
                aim, yaw_track=yaw_bias_track_offsets(
                    [(float(t), float(b)) for t, b in _yaw_rows],
                    [p.t for p in stab_path]))
            cert["yaw_bias_track"] = a.yaw_bias_track
            print(f"CLI| yaw bias track {len(_yaw_rows)} anchors")
        if a.subject_track and a.absolute_aim_track:
            raise ValueError(
                "--subject-track and --absolute-aim-track are both aim "
                "sources: pass one (a subject track file already carries "
                "its accepted anchors in the absolute-aim form)")
        if a.subject_track:
            am = (spec.profile.axis_map
                  if spec.profile is not None else None)
            if am is None:
                raise ValueError(
                    "subject track needs a measured axis map "
                    "(subject coordinates integrate the IMU attitude)")
            from steadycut.ingest.telemetry import read_telemetry as _rt3
            from steadycut.framing.subject_tracker import (
                load_track as _load_track_anchors, lost_spans as _lost_spans,
                track_to_aim_anchors as _track_anchors)
            imu_subj = _rt3(str(spec.source), profile=spec.profile)
            _samples = _load_track_anchors(a.subject_track)
            subj_lost_spans = [(s0 - spec.start, s1 - spec.start)
                               for s0, s1 in _lost_spans(_samples)]
            _world_anchors = sorted(_track_anchors(
                _samples, start=spec.start))
            n_anchors = len(_world_anchors)
            aim_coverage = ((_world_anchors[0][0], _world_anchors[-1][0])
                            if _world_anchors else None)
            _pred_holder = []
            if _world_anchors:
                _ctx = _world_aim_context(imu_subj, am, offset_ms,
                                          _world_anchors, spec.start)
                _append_pred_up(_pred_holder, _ctx,
                                [p.t for p in stab_path], spec.start)
                aim = dataclasses.replace(
                    aim, coverage=aim_coverage,
                    world_anchors=tuple(
                        (t + spec.start, y, p)
                        for t, y, p in _world_anchors),
                    world_context=_ctx, world_start=spec.start)
            cert["subject_track"] = a.subject_track
            cert["subject_track_anchors"] = n_anchors
            cert["subject_track_lost_spans_s"] = [
                [s0, s1] for s0, s1 in subj_lost_spans]
            from steadycut.framing.subject_tracker import (
                bridged_spans as _bridged_spans,
                coasted_spans as _coasted_spans,
                load_track as _load_track)
            _subj_track = _load_track(a.subject_track)
            _subj_bridged = [
                [b0 - spec.start, b1 - spec.start]
                for b0, b1 in _bridged_spans(_subj_track)]
            cert["subject_track_bridged_spans_s"] = _subj_bridged
            cert["subject_track_coasted_spans_s"] = [
                [c0 - spec.start, c1 - spec.start]
                for c0, c1 in _coasted_spans(_subj_track)]
            cert["subject_track_gap_policy"] = (
                "slerp_bridge_within_cap_else_interpolate_between_bracketing_accepted_anchors"
                if _subj_bridged else
                "interpolate_between_bracketing_accepted_anchors")
            if aim_coverage is not None:
                cert["absolute_aim_coverage_s"] = [aim_coverage[0],
                                                   aim_coverage[1]]
                cert["absolute_aim_gravity_levelled_in_coverage"] = True
            print(f"CLI| subject track {n_anchors} anchors "
                  f"({len(subj_lost_spans)} lost spans, "
                  f"{len(_subj_bridged)} bridged spans, "
                  f"{len(cert['subject_track_coasted_spans_s'])} coasted spans, world aim)")
        elif a.absolute_aim_track:
            am = (spec.profile.axis_map
                  if spec.profile is not None else None)
            if am is None:
                raise ValueError(
                    "absolute aim track needs a measured axis map "
                    "(subject coordinates integrate the IMU attitude)")
            from steadycut.ingest.telemetry import read_telemetry as _rt2
            imu_aim = _rt2(str(spec.source), profile=spec.profile)
            with open(a.absolute_aim_track) as _fh:
                _world_anchors = sorted(
                    (float(t), float(y), float(p))
                    for t, y, p in json.load(_fh))
            n_anchors = len(_world_anchors)
            aim_coverage = ((_world_anchors[0][0], _world_anchors[-1][0])
                            if _world_anchors else None)
            _pred_holder = []
            if _world_anchors:
                _ctx = _world_aim_context(imu_aim, am, offset_ms,
                                          _world_anchors, spec.start)
                _append_pred_up(_pred_holder, _ctx,
                                [p.t for p in stab_path], spec.start)
                aim = dataclasses.replace(
                    aim, coverage=aim_coverage,
                    world_anchors=tuple(
                        (t + spec.start, y, p)
                        for t, y, p in _world_anchors),
                    world_context=_ctx, world_start=spec.start)
            cert["absolute_aim_track"] = a.absolute_aim_track
            cert["absolute_aim_anchors"] = n_anchors
            if aim_coverage is not None:
                cert["absolute_aim_coverage_s"] = [aim_coverage[0],
                                                   aim_coverage[1]]
                cert["absolute_aim_gravity_levelled_in_coverage"] = True
            print(f"CLI| absolute aim track {n_anchors} anchors "
                  f"(world, per-point raw conversion)")
        else:
            aim_coverage = None
            _pred_holder = []
        # Projection is the one place the slots are written: every
        # framing source above landed on the Aim, and compose()
        # builds the renderer slots from the stabilisation path.
        pts = compose(aim, stab_path)
        # The coverage taper compose blended in: cert it beside the
        # coverage interval above, and hand its windows to the
        # shift-lens alpha below so the shift rides the same weight.
        _cov_taper = getattr(pts, "coverage_taper", None)
        if aim_coverage is not None and _cov_taper is not None:
            cert["coverage_taper"] = {
                "tapered": bool(_cov_taper["tapered"]),
                "entry_s": round(float(_cov_taper["entry_s"]), 4),
                "exit_s": round(float(_cov_taper["exit_s"]), 4),
                "entry_delta_deg": round(
                    float(_cov_taper["entry_delta_deg"]), 4),
                "exit_delta_deg": round(
                    float(_cov_taper["exit_delta_deg"]), 4),
            }
        # Manual fixed-view hold: the one slot replacement that runs
        # AFTER projection, on the composed renderer slots themselves.
        # The hold law is stated on Psi_F(slot) -- the sent angles the
        # renderer acts on -- so freezing after compose keeps the
        # delivered view exactly constant on every path (levelled or
        # not, framing pitch applied or passed through), where a
        # pre-framing freeze would be shifted by whatever the Aim adds
        # to pitch afterwards. The aim tracks refuse with --hold above,
        # so no coverage replacement ever composes over it. Outside
        # the segment the composed points pass through untouched:
        # hold-off slots are the unheld slots, bit for bit.
        if hold_window is not None:
            from steadycut.stabilization.hold import imu_window_for_hold
            from steadycut.stabilization.hold_autofit import (
                HoldRefusal, fit_and_validate_hold)
            _hold_t, _hold_g = imu_window_for_hold(
                spec.source, profile, spec.start, spec.duration, offset_ms)
            try:
                pts, _hold_cert, _gauge = fit_and_validate_hold(
                    spec.source, profile.lens, spec.start, pts,
                    _hold_t, _hold_g, profile.axis_map, hold_window)
            except HoldRefusal as exc:
                return refuse(f"--hold refused: {exc}",
                              "the hold is not encoded: pick a stationary "
                              "window whose view stays in anchor overlap "
                              "for the whole segment, or drop --hold")
            except ValueError as exc:
                return refuse(f"--hold cannot anchor: {exc}",
                              "pass a hold segment whose first second "
                              "contains path knots (a wider --corner "
                              "smoothing still keeps 20 Hz knots), or "
                              "drop --hold")
            cert["hold"] = _hold_cert
            _af = _hold_cert["autofit"]
            print(f"CLI| fixed-view hold {hold_window[0]:g}:{hold_window[1]:g}s "
                  f"(anchor mean delivered view of first 1s, per-window "
                  f"auto-fit: {_af['still_count']} stills, fit+validate "
                  f"{_af['fit_validate_s']:.1f}s, worst fit residual "
                  f"{_af['fit_residual_max_deg']:g}deg, worst closed-loop "
                  f"{max(v['residual_deg'] for v in _af['validation']):g}deg)")
        # level-vqf shifts ran in the builder before the aim and are
        # replaced inside coverage in projection; the cert must not
        # claim them there.
        if aim_coverage is not None and "level_vqf" in cert \
           and cert["level_vqf"].get("applied"):
            cert["level_vqf"]["replaced_in_absolute_aim_coverage"] = True
            cert["level_vqf"]["absolute_aim_coverage_s"] = [
                aim_coverage[0], aim_coverage[1]]
        # B2 fix: --level-vqf REPLACES the static shift (its shifts are
        # absolute, same formula). On refusal the static path applies as
        # the safe default; the cert records which leveller ran.
        _vqf_ok = bool(a.level_vqf and "level_vqf" in cert
                       and cert["level_vqf"].get("applied"))
        if a.no_level:
            cert["level"] = {"applied": False, "reason": "flag"}
        elif a.level_vqf and _vqf_ok:
            cert["level"] = {"applied": False,
                             "reason": "replaced by level_vqf"}
        else:
            # The static shift already ran in the builder, on every
            # point, before the aim above: covered rolls were replaced
            # by the aim without reading the base roll, so the result
            # matches a skip-inside-coverage application. Only
            # the certificate and the line remain here, fed by the
            # builder's record of the shift it measured.
            lv = path_info.get("level")
            if lv is not None:
                cert["level"] = {"applied": True, **lv}
                if aim_coverage is not None:
                    cert["level"]["skipped_in_absolute_aim_coverage"] = True
                    cert["level"]["absolute_aim_coverage_s"] = [
                        aim_coverage[0], aim_coverage[1]]
                print(f"CLI| level shift {lv['shift_deg']:+.1f}deg "
                      f"(|g| {lv['g_norm']:.2f}, {lv['span_s']:.0f}s)"
                      + (" (skipped inside absolute-aim coverage)"
                         if aim_coverage is not None else ""))
        # The output is claimed before the first byte is rendered: gyro and
        # 2D stages write a staged file under the lock, then publish()
        # moves it into place, so two renders never publish one file and
        # a crash never leaves a half-written clip behind.
        # Pixel horizon-lock serves absolute-aim (subject-track)
        # renders only, where slots level gyro prediction and the
        # sphere content can sit degrees off it, and it acts only
        # inside that aim's coverage interval (tapered at the
        # edges -- see horizon_lock_enabled). Opt out with env
        # STEADYCUT_NO_HORIZON_LOCK (any value other than "0"); the
        # POV/base path never requests it.
        _horizon_on = horizon_lock_enabled(
            aim_coverage, os.environ.get("STEADYCUT_NO_HORIZON_LOCK", ""))
        # Shift-lens is off by default even for --subject-track
        # renders (the only mode that ever requested it): inside
        # aim coverage, only with the STEADYCUT_SHIFT_LENS opt-in
        # and never against a STEADYCUT_NO_SHIFT_LENS opt-out; see
        # shift_lens_enabled. The POV/base path never requests it.
        _shift_on = shift_lens_enabled(
            a.subject_track, aim_coverage,
            os.environ.get("STEADYCUT_NO_SHIFT_LENS", ""),
            os.environ.get("STEADYCUT_SHIFT_LENS", ""))
        with claim_out(out) as staged:
            render_path(spec, pts, staged, preset=a.preset,
                        horizon_lock=_horizon_on,
                        horizon_pred_up=(_pred_holder[0]
                                           if _pred_holder else None),
                        horizon_coverage=(aim_coverage if _horizon_on
                                              else None),
                        shift_lens=_shift_on,
                        shift_lens_coverage=(aim_coverage if _shift_on
                                               else None),
                        shift_lens_coverage_taper=(
                            (_cov_taper["entry_s"], _cov_taper["exit_s"])
                            if _shift_on and _cov_taper is not None
                            else None))
            from steadycut.render import reframe as _rf
            if aim_coverage is not None:
                cert["horizon_lock"] = dict(
                    getattr(_rf.render, "horizon_record", {}))
                _hr = cert["horizon_lock"]
                if _hr.get("applied"):
                    print(f"CLI| horizon-lock corr max "
                          f"{_hr.get('max_corr_deg')}deg median "
                          f"{_hr.get('median_corr_deg')}deg "
                          f"({_hr.get('n_gated')}/{_hr.get('n_samples')} fits gated)")
                else:
                    print(f"CLI| horizon-lock off "
                          f"({_hr.get('reason', 'not requested')})")
            if a.subject_track:
                cert["shift_lens"] = dict(
                    getattr(_rf.render, "shift_lens_record", {}))
                _sr = cert["shift_lens"]
                if (not _sr.get("applied")
                        and os.environ.get("STEADYCUT_NO_SHIFT_LENS", "")
                        not in ("", "0")):
                    _sr["reason"] = "STEADYCUT_NO_SHIFT_LENS opt-out"
                elif (not _sr.get("applied")
                        and _sr.get("reason") == "not requested"
                        and aim_coverage is not None
                        and os.environ.get("STEADYCUT_SHIFT_LENS", "")
                        in ("", "0")):
                    _sr["reason"] = ("off by default for "
                                    "subject-track serving")
                if _sr.get("applied"):
                    print(f"CLI| shift-lens canvas "
                          f"{_sr.get('canvas')} alpha "
                          f"{_sr.get('alpha_min')}..{_sr.get('alpha_max')} "
                          f"max shift {_sr.get('max_shift_px')}px")
                else:
                    print(f"CLI| shift-lens off "
                          f"({_sr.get('reason', 'not requested')})")
            cert["stitch"] = dict(_rf.render.stitch_record)
            st = cert["stitch"]
            if st["method"] == "blend":
                print(f"CLI| stitch blend (gain "
                      f"{'+'.join(f'{g:.3f}' for g in st['gain'])}"
                      f"{', measured' if st.get('gain_measured') else ', default'})")
            else:
                print("CLI| stitch legacy")

            # 5. bounded 2D residual pass -- BEFORE the certificate, so the
            #    numbers describe the file that is actually delivered rather
            #    than the gyro stage underneath it. Its own track supplies
            #    the inlier count the weak-tracking gate needs.
            if not a.no_2d:
                hybrid = tmp / "hybrid.mp4"
                pre = hybrid_correct(staged, hybrid)
                if float(np.median(pre.inliers)) < 150:
                    cert["two_d"] = {"applied": False,
                                     "reason": "weak tracking"}
                    print("CLI| WARN weak tracking: skipping 2D pass, "
                          "gyro clip stands")
                else:
                    # The pass is not always an improvement, so it has to
                    # earn its place: measured on real windows it cut the
                    # far-field residual on six of seven, and on the seventh
                    # it more than DOUBLED the jitter while also raising the
                    # rms. So the gyro clip stands whenever the pass makes
                    # the far field worse -- judged on the delivered
                    # quantity, at the delivered size, not on the pass's own
                    # idea of its residual. Same rule the image-only path
                    # already applies.
                    gyro_score = far_field_score(staged, render_size=size)
                    fixed_score = far_field_score(hybrid, render_size=size)
                    if fixed_score["jitter_px"] <= gyro_score["jitter_px"]:
                        # Never warp in place: write aside, then move into
                        # place.
                        publish(hybrid, staged)
                        # Record what was actually run, read from the
                        # production defaults rather than restated: the
                        # certificate describes the delivered file, and that
                        # includes the pass that produced it.
                        import inspect
                        hy = inspect.signature(hybrid_correct).parameters
                        cert["two_d"] = {"applied": True,
                                         "sigma": hy["sigma"].default,
                                         "bound": hy["bound"].default,
                                         "zoom": hy["zoom"].default,
                                         "gyro": gyro_score,
                                         "corrected": fixed_score}
                        print("CLI| 2D residual pass applied")
                    else:
                        cert["two_d"] = {"applied": False,
                                         "reason": "the pass made the far "
                                         "field worse",
                                         "gyro": gyro_score,
                                         "corrected": fixed_score}
                        print(f"CLI| 2D pass made the far field worse "
                              f"(jitter {gyro_score['jitter_px']:.2f} -> "
                              f"{fixed_score['jitter_px']:.2f} px): "
                              f"gyro clip stands")
            else:
                cert["two_d"] = {"applied": False, "reason": "--no-2d"}
            publish(staged, out)
    except OutputLocked as exc:
        return refuse(str(exc), "wait for the other render to finish, "
                                "or pick another --out")
    except Exception as exc:
        return refuse(f"render failed ({exc})", "no clip claimed")
    print(f"CLI| wrote {out}")
    _mark("path+bake")

    # 6. residual certificate, measured on the delivered file with the
    #    validated estimator: the far field is the landscape, and it carries
    #    TWO numbers because sway and jitter are different faults.
    traj = track_far(out)
    dy = traj.deltas[:, 1] / plate_scale(spec.fov)[1]
    pr = gyro_pitch_per_frame(a.source, a.start, len(dy),
                              axis_map=profile.axis_map)
    r = correlate(pr, dy)
    raw = tmp / "raw.mp4"
    render_constant(spec, raw)
    corrected_score = far_field_score(out, render_size=size)
    raw_score = far_field_score(raw, render_size=size)
    cert["residual_r"] = r
    cert["far_field"] = {"render_size": list(size),
                         "corrected": corrected_score, "raw": raw_score}
    # Same rule as the 2D pass one level down: the delivered file must beat
    # the unstabilized baseline, judged on the delivered quantity. A mistimed
    # gyro correction doubles wheel-frequency shake instead of removing it,
    # and the numbers proving that are already computed here -- so a file
    # that loses to raw says so loudly instead of shipping quietly.
    worse_jitter = (corrected_score["jitter_px"] > raw_score["jitter_px"])
    worse_rms = corrected_score["rms_px"] > raw_score["rms_px"]
    cert["worse_than_raw"] = bool(worse_jitter or worse_rms)
    if cert["worse_than_raw"]:
        print(f"CLI| WARN delivered file worse than raw "
              f"(jitter {raw_score['jitter_px']:.2f} -> "
              f"{corrected_score['jitter_px']:.2f} px, rms "
              f"{raw_score['rms_px']:.2f} -> {corrected_score['rms_px']:.2f} "
              f"px): check sync offset and the 2D pass")
    # Roll gets its own column. The far-field numbers are both translation of
    # the landscape, and a delivered clip can bank ten degrees within five
    # seconds while they read clean -- so the one axis with no column became the
    # one axis nobody measured. See roll_score for why it is the rate and not
    # the absolute bank.
    corrected_roll = roll_score(out)
    raw_roll = roll_score(raw)
    cert["roll"] = {"corrected": corrected_roll, "raw": raw_roll}
    # Level gets a column too, and it is the one that says it CANNOT answer yet.
    # Six designs for the bank were measured against renders carrying a
    # commanded roll and all six failed, so the column publishes the far-field
    # roll diagnostics and an explicit "not measured" rather than a small number
    # standing where a large fault is. See steadycut/metrics/level.py.
    cert["level"] = {"corrected": level_score(out), "raw": level_score(raw)}
    print(f"CLI| residual-vs-gyro r={r:+.3f} (small = explained part removed)")
    print(f"CLI| far field rms {raw_score['rms_px']:.2f} -> "
          f"{corrected_score['rms_px']:.2f} px  (jitter "
          f"{raw_score['jitter_px']:.2f} -> {corrected_score['jitter_px']:.2f})")
    print(f"CLI| roll rate   {raw_roll['mean_abs_deg_per_frame']:.3f} -> "
          f"{corrected_roll['mean_abs_deg_per_frame']:.3f} deg/frame "
          f"(rms {raw_roll['rms_deg_per_frame']:.3f} -> "
          f"{corrected_roll['rms_deg_per_frame']:.3f})")
    print("CLI| level       bank NOT measured (far-field roll accumulator is "
          "not stable across framing); see cert level.why")
    if abs(r) > 0.5:
        print("CLI| WARN correction unverified: residual still gyro-locked")

    cert["corner_hz"] = corner
    cert["yaw_corner_hz"] = yaw_corner  # None = legacy single-tau path
    cert["yaw_adaptive_hz"] = yaw_adaptive
    _mark("validate+2d")
    cert["timing"] = _timing
    cert_path = out.with_suffix(".cert.json")
    cert_path.write_text(json.dumps(cert, indent=1, default=str))
    print(f"CLI| certificate {cert_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
