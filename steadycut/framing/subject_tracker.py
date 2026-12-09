"""Third-person subject tracker: seed -> stride crops -> WORLD track v1.

A user seed (drag-box in the GUI; programmatic here) is a WORLD
direction plus an angular size. TrackerNano runs at ~10 Hz stride on
rectilinear crops rendered around the predicted subject direction;
each accepted box centre is converted crop-pixel -> BODY ray -> WORLD
direction ONLY through `framing.subject_coords`, with the crop centre
named at every step.

Crop-frame invariant: a box is measured in the crop rendered around
the prediction for THAT sample. The crop centre (BODY yaw/pitch at
sample time) is saved before `tracker.update` and the box is converted
against that saved centre -- never against the updated prediction.
Converting against the new centre would add the tracker's own step
between samples to every measurement and read as drift.

Frames (see `subject_coords`): BODY is the camera frame at the sample
instant, WORLD is the body frame at the first IMU sample integrated
gyro-only (`body_attitudes`). Track v1 yaw/pitch are WORLD degrees,
yaw unwrapped along the track.

Lost semantics: a sample is lost when the update fails, the tracking
score collapses, the box is unrecoverable in the crop
(degenerate/outside), the box centre sits implausibly far from the
crop centre (corner-sanity bound, see `track_subject`), or the patch
appearance has collapsed versus the last accepted patch (deep
threshold, see `track_subject`). Once lost, a run stays lost and
reports hold-last direction: re-acquisition requires a manual re-seed
joining segments, never a silent identity switch. How the aim bridges
a lost span (interpolation versus hold-last) is the consumer's
policy; this module only emits honest flags. `track_to_aim_anchors`
drops lost samples, so its consumer currently interpolates between
the bracketing accepted anchors -- including across long spans.

Sources stream sequentially: providers decode forward only (requests
must be non-decreasing in t), so per-sample cost includes the stride
decodes between samples. The seed crop additionally decodes the whole
media prefix before the seed (see `TrackStats` for the split).
`.insv` random access is not a provider here; LRV/proxy renders are.
"""
from __future__ import annotations

import dataclasses
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np

from steadycut.framing.subject_coords import (
    body_dir_to_world_dir, dir_to_yaw_pitch, rectilinear_pixel_ray,
    sample_attitude, world_to_body_dir, yaw_pitch_to_dir)

TRACK_FORMAT_KEYS = ("t", "yaw", "pitch", "conf", "lost")
DEFAULT_CROP_HW = (256, 256)
DEFAULT_CROP_FOV_DEG = 60.0
# Makernotes per-lens half-FOVs for the X4 (insta360_x4.py module note:
# 91.065/90.300 deg, the lens defaults the crop provider renders with).
LRV_HALF_FOV_DEG = (91.065, 90.300)


def _angle_between_deg(a, b):
    return float(np.degrees(np.arccos(np.clip(
        float(np.dot(a, b)), -1.0, 1.0))))


def _unwrap_near(yaw_deg, reference_deg):
    """Shift yaw by whole turns to the branch nearest the reference."""
    y = float(yaw_deg)
    while y - reference_deg > 180.0:
        y -= 360.0
    while y - reference_deg <= -180.0:
        y += 360.0
    return y


# ------------------------------------------------------------------ seed/track
@dataclasses.dataclass(frozen=True)
class TrackSeed:
    """Drag-box seed: WORLD centre direction + angular box size (deg).

    `world_yaw_deg`/`world_pitch_deg` name the frame (WORLD, see
    `subject_coords.body_attitudes`); `size_deg` is the box width (and
    height: crops are square) angular size. The subject must be visible
    in the preview at seed time (v1 limit: no off-screen seeding).
    """
    t: float
    world_yaw_deg: float
    world_pitch_deg: float
    size_deg: float

    def __post_init__(self):
        if not (math.isfinite(self.t) and math.isfinite(self.world_yaw_deg)
                and math.isfinite(self.world_pitch_deg)
                and math.isfinite(self.size_deg)):
            raise ValueError(f"seed values must be finite: {self!r}")
        if self.size_deg <= 0:
            raise ValueError(f"seed size_deg must be positive: {self!r}")


@dataclasses.dataclass(frozen=True)
class TrackSample:
    """One stride sample of track format v1, WORLD yaw/pitch (deg).

    On lost samples yaw/pitch are hold-last placeholders (the last
    accepted direction) and conf is the tracker's score when the
    update itself succeeded -- which stays high (0.93-0.99) for a
    sample lost on appearance collapse -- else 0. Consumers must
    key on `lost`, never aim at a lost sample's angles or conf.
    """
    t: float
    yaw_deg: float
    pitch_deg: float
    conf: float
    lost: bool

    def to_dict(self):
        return {"t": float(self.t), "yaw": float(self.yaw_deg),
                "pitch": float(self.pitch_deg), "conf": float(self.conf),
                "lost": bool(self.lost)}


@dataclasses.dataclass(frozen=True)
class TrackStats:
    """Wall-time accounting for one tracking run.

    `sample_ms_*` is per-stride-sample wall (sequential decode inside
    the provider crop + crop render + tracker update + coordinate
    conversions). `seed_ms` is the seed crop plus tracker init: for a
    streaming provider the seed crop decodes the whole media prefix
    before the seed, so `seed_prefix_ms` separates that prefix decode
    (and `prefix_s` the media seconds it covers) from the tracked
    span. `wall_ratio` is total loop wall (seed included) over the
    tracked span; `span_wall_ratio` excludes the seed entirely, so a
    late seed does not inflate the per-span cost. Quote both, with
    the prefix, when reporting wall time against any cumulative gate.
    """
    n_samples: int
    n_lost: int
    seed_ms: float
    sample_ms_median: float
    sample_ms_p90: float
    wall_s: float
    span_s: float
    prefix_s: float = 0.0        # media seconds decoded before the seed
    seed_prefix_ms: float = 0.0  # wall ms of that prefix decode + render

    @property
    def wall_ratio(self):
        return self.wall_s / self.span_s if self.span_s > 0 else 0.0

    @property
    def span_wall_ratio(self):
        span_wall = self.wall_s - self.seed_ms / 1000.0
        return span_wall / self.span_s if self.span_s > 0 else 0.0


@dataclasses.dataclass(frozen=True)
class TrackResult:
    samples: list
    stats: TrackStats


def write_track(path, samples) -> Path:
    """Write track format v1: a JSON list of {t, yaw, pitch, conf, lost}."""
    path = Path(path)
    path.write_text(json.dumps([s.to_dict() for s in samples], indent=1))
    return path


def load_track(path) -> list:
    """Load and strictly validate track format v1.

    Exactly the v1 keys, finite numbers, conf in [0, 1], lost a real
    bool, times strictly increasing: a malformed or stale-format file
    refuses here instead of aiming the render at garbage.
    """
    data = json.loads(Path(path).read_text())
    if not isinstance(data, list):
        raise ValueError(f"subject track {path}: top level must be a list")
    out, prev_t = [], None
    for i, row in enumerate(data):
        if not isinstance(row, dict) or set(row) != set(TRACK_FORMAT_KEYS):
            raise ValueError(
                f"subject track {path} sample {i}: keys must be exactly "
                f"{sorted(TRACK_FORMAT_KEYS)}, got {sorted(row) if isinstance(row, dict) else type(row).__name__}")
        t, yaw, pitch, conf, lost = (row["t"], row["yaw"], row["pitch"],
                                     row["conf"], row["lost"])
        if type(lost) is not bool:
            raise ValueError(f"subject track sample {i}: lost must be bool, got {lost!r}")
        vals = (t, yaw, pitch, conf)
        if any(isinstance(v, bool) or not isinstance(v, (int, float))
               or not math.isfinite(float(v)) for v in vals):
            raise ValueError(f"subject track sample {i}: non-numeric/non-finite {vals!r}")
        if not 0.0 <= float(conf) <= 1.0:
            raise ValueError(f"subject track sample {i}: conf {conf} outside [0, 1]")
        if prev_t is not None and not float(t) > prev_t:
            raise ValueError(f"subject track sample {i}: t not strictly increasing")
        prev_t = float(t)
        out.append(TrackSample(t=float(t), yaw_deg=float(yaw),
                               pitch_deg=float(pitch), conf=float(conf),
                               lost=bool(lost)))
    return out


def track_to_aim_anchors(samples, start=0.0):
    """V1 samples -> absolute-aim anchors [(t, yaw_deg, pitch_deg)].

    Lost samples carry no anchor (their angles are hold-last
    placeholders); accepted yaw is unwrapped along the accepted series
    so a seam-crossing track interpolates the short way in the aim.
    Anchor times are clip-relative (v1 media time minus `start`, the
    clip start on the media clock), matching the absolute-aim track
    contract `_apply_world_aim_anchors` consumes.
    """
    acc = [s for s in samples if not s.lost]
    if not acc:
        return []
    from steadycut.render.reframe import unwrap_deg_series
    yaws = unwrap_deg_series([s.yaw_deg for s in acc])
    return [(float(s.t) - float(start), float(y), float(s.pitch_deg))
            for s, y in zip(acc, yaws)]


def lost_spans(samples):
    """[(first_lost_t, last_lost_t), ...] runs of lost samples (v1 clock)."""
    spans, start, last = [], None, None
    for s in samples:
        if s.lost:
            if start is None:
                start = s.t
            last = s.t
        elif start is not None:
            spans.append((start, last))
            start = None
    if start is not None:
        spans.append((start, last))
    return spans


def seed_box_in_crop(size_deg, crop_hw, crop_fov_deg):
    """Centred square seed box (x, y, w, h) px for an angular size.

    Width from the pinhole focal length of the crop: a box of angular
    width `size_deg` centred on the crop spans 2*f*tan(size/2) px.
    Clamped inside the crop with a small margin.
    """
    h, w = crop_hw
    fpx = (w / 2.0) / math.tan(math.radians(crop_fov_deg) / 2.0)
    side = int(round(2.0 * fpx * math.tan(math.radians(size_deg) / 2.0)))
    side = max(8, min(side, min(w, h) - 4))
    return ((w - side) // 2, (h - side) // 2, side, side)


def make_nano_tracker(model_dir=None):
    """TrackerNano on the pinned weights via `models.ensure` (no download
    at import; first use fetches into the models cache, verified)."""
    from steadycut import models
    root = models.ensure("nanotrack", directory=model_dir)
    params = cv2.TrackerNano_Params()
    params.backbone = str(Path(root) / "nanotrack_backbone_sim.onnx")
    params.neckhead = str(Path(root) / "nanotrack_head_sim.onnx")
    return cv2.TrackerNano_create(params)


# --------------------------------------------------------------------- crops
def _crop_ray_grid(crop_hw, hfov_deg, centre_yaw_deg, centre_pitch_deg):
    """BODY rays (h, w, 3) for every crop pixel, centre named.

    The trailing `..., None` is the broadcast shape
    `rectilinear_pixel_ray` needs for a pixel grid against a scalar
    centre basis: (h, w, 1) against (3,) -> (h, w, 3).
    """
    h, w = crop_hw
    ys, xs = np.mgrid[0:h, 0:w].astype(float)
    return rectilinear_pixel_ray(xs[..., None], ys[..., None], w, h,
                                 hfov_deg, centre_yaw_deg,
                                 centre_pitch_deg)


class _SequentialVideoCrops:
    """Forward-only sequential decode; crop requests non-decreasing in t.

    Frame i is stamped t0 + i/fps (media time as the caller defines
    it). Decode is streaming: no seeking, per-sample cost includes the
    stride frames decoded-and-skipped between samples.
    """

    def __init__(self, path, t0=0.0):
        self._cap = cv2.VideoCapture(str(path))
        if not self._cap.isOpened():
            raise ValueError(f"cannot open video for subject crops: {path}")
        fps = float(self._cap.get(cv2.CAP_PROP_FPS))
        self.fps = fps if fps > 0 else 30.0
        self._t0 = float(t0)
        self._idx = -1
        self._frame = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False

    def close(self):
        self._cap.release()

    def _advance(self, t):
        if self._frame is not None and t < self._t0 + self._idx / self.fps - 1e-9:
            raise ValueError(
                "subject crop requests must be non-decreasing in t "
                f"(streaming decode): asked {t} after "
                f"{self._t0 + self._idx / self.fps}")
        while self._frame is None or self._t0 + self._idx / self.fps < t - 1e-6:
            ok, frame = self._cap.read()
            if not ok:
                raise ValueError(
                    f"subject crop at t={t}: sequential decode ended at "
                    f"frame {self._idx} (t={self._t0 + self._idx / self.fps:.3f})")
            self._frame = frame
            self._idx += 1
        return self._frame

    def crop(self, t, centre_yaw_body_deg, centre_pitch_body_deg,
             crop_hw=DEFAULT_CROP_HW, crop_fov_deg=DEFAULT_CROP_FOV_DEG):
        raise NotImplementedError


class EquirectVideoCrops(_SequentialVideoCrops):
    """Rectilinear crops from an equirectangular sphere video.

    Pixels outside the source wrap (BORDER_WRAP both axes): correct
    across the yaw seam, unreliable for crops centred on a pole.
    """

    def crop(self, t, centre_yaw_body_deg, centre_pitch_body_deg,
             crop_hw=DEFAULT_CROP_HW, crop_fov_deg=DEFAULT_CROP_FOV_DEG):
        frame = self._advance(float(t))
        h, w = frame.shape[:2]
        rays = _crop_ray_grid(crop_hw, crop_fov_deg,
                              centre_yaw_body_deg, centre_pitch_body_deg)
        lon = np.degrees(np.arctan2(rays[..., 0], rays[..., 2]))
        lat = np.degrees(np.arcsin(np.clip(rays[..., 1], -1.0, 1.0)))
        mx = ((lon + 180.0) / 360.0 * w).astype(np.float32)
        my = ((90.0 - lat) / 180.0 * h).astype(np.float32)
        return cv2.remap(frame, mx, my, cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_WRAP)


class DualFisheyeVideoCrops(_SequentialVideoCrops):
    """Rectilinear crops from a dual-fisheye (LRV) frame, both lenses.

    The frame is two square lens images side by side.
    Each lens is equidistant about its own circle (fitted on the first
    frame via `factory.fit_lens_circle`, or supplied as `(cx, cy, r)`
    per half). Lens axes follow `render.sphere_maps.lens_to_sphere`:
    front lens pixel right = +BODY x, down = -BODY up, axis +BODY z;
    back lens pixel right = -BODY x, down = -BODY up, axis -BODY z.
    A crop pixel renders from the front lens when its BODY z >= 0 and
    from the back lens otherwise, so a crop straddling the +-90 deg
    stitch meridian (the front/back seam) renders continuously from
    both halves instead of clipping at one lens rim.
    """

    def __init__(self, path, t0=0.0, lens_circles=None,
                 half_fov_deg=LRV_HALF_FOV_DEG):
        super().__init__(path, t0=t0)
        self._lens_circles = lens_circles
        self._half_fov_rad = tuple(math.radians(float(v))
                                   for v in half_fov_deg)

    def _circles(self, frame):
        if self._lens_circles is None:
            from steadycut.ingest.cameras.factory import fit_lens_circle
            hw = frame.shape[1] // 2
            fits = [fit_lens_circle(frame[:, :hw]),
                    fit_lens_circle(frame[:, hw:])]
            for f in fits:
                if f["n"] <= 200:
                    raise ValueError(
                        f"dual-fisheye lens circle fit weak (n={f['n']}): "
                        "subject crops need a fitted LRV lens circle")
            self._lens_circles = tuple(
                (f["cx"], f["cy"], f["r"]) for f in fits)
        return self._lens_circles

    def crop(self, t, centre_yaw_body_deg, centre_pitch_body_deg,
             crop_hw=DEFAULT_CROP_HW, crop_fov_deg=DEFAULT_CROP_FOV_DEG):
        frame = self._advance(float(t))
        circles = self._circles(frame)
        hw = frame.shape[1] // 2
        rays = _crop_ray_grid(crop_hw, crop_fov_deg,
                              centre_yaw_body_deg, centre_pitch_body_deg)
        x, y, z = rays[..., 0], rays[..., 1], rays[..., 2]
        mx = np.empty(z.shape, np.float32)
        my = np.empty(z.shape, np.float32)
        for side, axis_z, (cx, cy, r), hfov in (
                (0, z, circles[0], self._half_fov_rad[0]),
                (1, -z, circles[1], self._half_fov_rad[1])):
            sel = (z >= 0) if side == 0 else (z < 0)
            if not sel.any():
                continue
            cos_inc = np.clip(axis_z[sel], -1.0, 1.0)
            inc = np.arccos(cos_inc)
            sin_inc = np.maximum(np.sin(inc), 1e-9)
            rho = r * inc / hfov
            # Front: pixel (right, down) ~ (+x, -y)/sin. Back
            # (lens_to_sphere back=True): ~ (-x, -y)/sin.
            sgn = 1.0 if side == 0 else -1.0
            mx[sel] = (side * hw + cx + rho * sgn * x[sel] / sin_inc).astype(np.float32)
            my[sel] = (cy - rho * y[sel] / sin_inc).astype(np.float32)
        return cv2.remap(frame, mx, my, cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE)


def stride_sample_times(start_t, end_t, fps, hz=10.0):
    """Media times at ~`hz` on the frame grid: every round(fps/hz)-th
    frame from the first frame at/after `start_t` to `end_t`."""
    if fps <= 0 or hz <= 0:
        raise ValueError(f"fps/hz must be positive, got fps={fps} hz={hz}")
    stride = max(1, int(round(fps / hz)))
    first = int(math.ceil(start_t * fps - 1e-9))
    last = int(math.floor(end_t * fps + 1e-9))
    return [i / fps for i in range(first, last + 1, stride)]


# -------------------------------------------------------------------- tracker
def _patch_signature(crop, box):
    """32x32 blurred grey patch at `box`, or None if unrecoverable.

    The 5x5 blur before the downscale suppresses single-pixel box
    jitter and resampling noise, so the NCC against the last accepted
    patch tracked below reflects appearance change, not alignment
    noise (measured: it deepens the occlusion onset from -0.23 to
    -0.29 while healthy dips stay shallow; see `track_subject`).
    """
    h, w = crop.shape[:2]
    x, y, bw, bh = (float(v) for v in box)
    if not all(math.isfinite(v) for v in (x, y, bw, bh)):
        return None
    if bw < 4 or bh < 4 or bw > w or bh > h:
        return None
    cx, cy = x + bw / 2, y + bh / 2
    if not (0.0 <= cx <= w and 0.0 <= cy <= h):
        return None
    x0, y0 = int(round(x)), int(round(y))
    x1, y1 = int(round(x + bw)), int(round(y + bh))
    x0, x1 = max(0, x0), min(w, x1)
    y0, y1 = max(0, y0), min(h, y1)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None
    patch = crop[y0:y1, x0:x1]
    gray = patch if patch.ndim == 2 else cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    return cv2.resize(gray, (32, 32)).astype(float).ravel()


def _ncc(a, b):
    a = a - a.mean()
    b = b - b.mean()
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(a @ b / denom) if denom > 0 else 0.0


def _tracking_score(tracker):
    get = getattr(tracker, "getTrackingScore", None)
    if get is None:
        return 1.0
    try:
        return float(get())
    except Exception:
        return 1.0


def track_subject(provider, seed, t_stamps, q_w, sample_times, *,
                  crop_hw=DEFAULT_CROP_HW,
                  crop_fov_deg=DEFAULT_CROP_FOV_DEG,
                  tracker_factory=None, conf_min=0.5,
                  max_step_deg=35.0, appearance_min=-0.15):
    """Track the seeded subject over `sample_times` (ascending, >= seed.t).

    Prediction is the last accepted WORLD direction (recentre on the
    last measurement, no velocity term -- extrapolating a velocity
    from jittery 10 Hz measurements feeds back into the crop centre
    and amplifies during ego-motion spikes), converted to the BODY
    crop centre at each sample time through the attitude there -- ego
    rotation is removed by the conversion. The caller must build
    `q_w` with the same sync offset the render uses (the measured
    sync offset for the job); a producer/render offset mismatch shows
    up as a false step during ego-motion whips.

    Lost gates, in order: update failure, tracking score below
    `conf_min`, unrecoverable box, appearance collapse (blurred-patch
    NCC against the last accepted patch below `appearance_min`), and
    the centre-step sanity bound (box centre more than
    `max_step_deg` from the crop centre).

    The appearance threshold is a deep-collapse bound, not a
    similarity floor. Measured on this code path (opencv-python-headless
    5.1.0.95): the healthy minima are +0.563 (fisheye seam crossing,
    score 0.99) and +0.114 (real dual-fisheye segment at the measured
    sync offset, score >= 0.93), while the synthetic occlusion
    onset lands at -0.288 in one stride (score still 0.79, centre
    step 14.7 deg, error 15.3 deg -- neither the score gate nor any
    step bound near the healthy range catches it). The -0.15 default
    sits between the two populations with roughly 0.26 of margin on
    the healthy side (real segment) and 0.14 on the occlusion side.
    Hysteresis (wait
    for N consecutive bad samples, not accepting suspects) was tried
    and measured unsafe: on the occluder the next sample's patch
    correlates ~0 against the last accepted subject patch by chance
    and is accepted 16 deg off ground truth, poisoning the reference.
    A seed-anchored reference likewise cannot separate the cases:
    healthy real appearance drifts to -0.33 against the seed over a
    24 s segment. Each box converts against the crop centre saved
    for that sample (see module docstring). Once lost, always lost.

    The step bound is crop sanity, not an occlusion falsifier: a box
    centre inside a square crop of `crop_fov_deg` spans at most the
    corner angle (39.23 deg for the default 60 deg crop), so a bound
    at or above that (a 45 deg bound) can never fire. The
    35 deg default keeps it live for corner jumps while staying
    clear of healthy tracks (measured healthy maxima: 5.2 deg
    centre offset on the real segment at the measured sync offset,
    2.3 deg on the seam crossing, 0.9 deg synthetic). Occlusion is caught by
    the appearance bound above, not by this gate.

    `provider.crop(t, yaw_body, pitch_body, crop_hw, crop_fov_deg)`
    must render the rectilinear crop centred on that BODY direction at
    media time t; requests are in increasing t (streaming providers
    decode forward only).
    """
    times = [float(t) for t in sample_times]
    if not times or any(b <= a for a, b in zip(times, times[1:])):
        raise ValueError("sample_times must be strictly increasing")
    if times[0] < seed.t - 1e-9:
        raise ValueError(f"sample_times start {times[0]} before seed t={seed.t}")
    tracker = (tracker_factory() if tracker_factory is not None
               else make_nano_tracker())
    wall0 = time.perf_counter()

    def body_yaw_pitch(world_yaw, world_pitch, t):
        q = sample_attitude(t_stamps, q_w, t)
        d = world_to_body_dir(yaw_pitch_to_dir(world_yaw, world_pitch), q)
        y, p = dir_to_yaw_pitch(d)
        return float(y), float(p), np.asarray(d, float)

    # Seed crop: centre is the seed WORLD direction in BODY at seed.t.
    # This crop call is also the prefix decode for streaming providers
    # (frame 0 up to seed.t), timed separately below.
    seed_yb, seed_pb, _ = body_yaw_pitch(seed.world_yaw_deg,
                                         seed.world_pitch_deg, seed.t)
    seed_crop_centre = (seed_yb, seed_pb)      # crop frame of the seed box
    prefix_t0 = time.perf_counter()
    seed_crop = provider.crop(seed.t, seed_yb, seed_pb,
                              crop_hw, crop_fov_deg)
    seed_prefix_ms = (time.perf_counter() - prefix_t0) * 1000.0
    box = seed_box_in_crop(seed.size_deg, crop_hw, crop_fov_deg)
    tracker.init(seed_crop, box)
    seed_ms = (time.perf_counter() - wall0) * 1000.0
    last_sig = _patch_signature(seed_crop, box)
    if last_sig is None:
        raise ValueError(f"seed box {box} unrecoverable in seed crop")

    accepted = [(seed.t, float(seed.world_yaw_deg), float(seed.world_pitch_deg))]
    samples = [TrackSample(t=float(seed.t), yaw_deg=float(seed.world_yaw_deg),
                           pitch_deg=float(seed.world_pitch_deg), conf=1.0,
                           lost=False)]
    lost = False
    sample_ms = []

    def predicted_world(t):
        _t, y, p = accepted[-1]
        return y, p

    for t in times:
        if t <= seed.t + 1e-9:
            continue                      # the seed sample covers seed.t
        t_start = time.perf_counter()
        pred_yaw_w, pred_pitch_w = predicted_world(t)
        # Crop centre for THIS sample, in BODY at t. Saved now and used
        # for the box conversion below, whatever the prediction becomes
        # after this update (crop-frame invariant).
        crop_yb, crop_pb, crop_dir_body = body_yaw_pitch(
            pred_yaw_w, pred_pitch_w, t)
        crop_centre_body = (crop_yb, crop_pb)
        crop = provider.crop(t, crop_yb, crop_pb, crop_hw, crop_fov_deg)
        hold_yaw, hold_pitch = accepted[-1][1], accepted[-1][2]
        if lost:
            samples.append(TrackSample(t=t, yaw_deg=hold_yaw,
                                       pitch_deg=hold_pitch, conf=0.0,
                                       lost=True))
            sample_ms.append((time.perf_counter() - t_start) * 1000.0)
            continue
        ok, tbox = tracker.update(crop)
        score = _tracking_score(tracker)
        conf = float(np.clip(score, 0.0, 1.0)) if ok else 0.0
        sig = _patch_signature(crop, tbox) if ok else None
        reason_lost = (not ok or score < conf_min or sig is None
                       or _ncc(sig, last_sig) < appearance_min)
        centre_body_dir = None
        if not reason_lost:
            bx, by, bw, bh = (float(v) for v in tbox)
            centre_body_dir = rectilinear_pixel_ray(
                bx + bw / 2, by + bh / 2, crop_hw[1], crop_hw[0],
                crop_fov_deg, crop_centre_body[0], crop_centre_body[1])
            if _angle_between_deg(centre_body_dir, crop_dir_body) > max_step_deg:
                reason_lost = True
        if reason_lost:
            lost = True
            samples.append(TrackSample(t=t, yaw_deg=hold_yaw,
                                       pitch_deg=hold_pitch, conf=conf,
                                       lost=True))
        else:
            # Box centre (in the saved crop frame) -> BODY ray -> WORLD.
            world_dir = body_dir_to_world_dir(
                centre_body_dir, sample_attitude(t_stamps, q_w, t))
            wy, wp = dir_to_yaw_pitch(world_dir)
            wy = _unwrap_near(float(wy), accepted[-1][1])
            accepted.append((t, wy, float(wp)))
            last_sig = sig
            samples.append(TrackSample(t=t, yaw_deg=wy,
                                       pitch_deg=float(wp), conf=conf,
                                       lost=False))
        sample_ms.append((time.perf_counter() - t_start) * 1000.0)

    wall_s = time.perf_counter() - wall0
    span_s = samples[-1].t - seed.t if len(samples) > 1 else 0.0
    provider_t0 = float(getattr(provider, "_t0", 0.0) or 0.0)
    stats = TrackStats(
        n_samples=len(samples),
        n_lost=sum(1 for s in samples if s.lost),
        seed_ms=seed_ms,
        sample_ms_median=float(np.median(sample_ms)) if sample_ms else 0.0,
        sample_ms_p90=float(np.percentile(sample_ms, 90)) if sample_ms else 0.0,
        wall_s=wall_s, span_s=float(span_s),
        prefix_s=float(seed.t - provider_t0),
        seed_prefix_ms=float(seed_prefix_ms))
    return TrackResult(samples=samples, stats=stats)
