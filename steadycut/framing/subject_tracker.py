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
crop centre (corner-sanity bound, see `track_subject`), the patch
appearance has collapsed versus the last accepted patch (deep
threshold, see `track_subject`), or a rival patch matches the seed
template about as well as the tracked patch nearby (identity
ambiguity at a crossing, see `track_subject`). Once lost, a run stays
lost and reports hold-last direction: re-acquisition requires a manual
re-seed joining segments (`track_subject_with_reseeds`), never a silent
identity switch. A joined segment boundary is an identity break by
construction: the last sample before each later seed is marked lost,
so every seed boundary appears in `lost_spans` (and thus the cert and
aim spans) whatever the seam step -- a mid-lock re-seed to another
subject, or a drift correction, never joins as continuous lock.

Bridging (opt-in, offline): `bridge_lost_spans` replaces a lost span
bounded by accepted samples on both sides with sphere-slerp samples
between the bracketing WORLD directions, marked `bridged=True` and
`lost=False` with a reduced confidence ceiling. It runs only when a
caller passes a duration cap (`bridge_max_gap_s` on the join/reseed
path; a single-seed run has no bounded span -- its lost run is
terminal -- so it never bridges). Bridging asserts the bracketing
samples are the same subject: enable it only for same-subject
re-seeds (e.g. re-acquisition after a stitch-seam traverse), never
for an identity switch. Bridged samples are usable aim anchors
(`track_to_aim_anchors` includes them) but are never presented as
measured lock: `bridged_spans` and `TrackStats.n_bridged` report them
separately, and the cert carries `subject_track_bridged_spans_s`.
Coasting (opt-in, online): with `coast_max_s` passed to
`track_subject`, an appearance failure while the crop straddles the
provider's stitch meridian does not end the track: the sample is
provisionally emitted at the predicted WORLD direction
(`predicted_world`, reduced `COAST_CONF`, `coasted=True`), the Nano
template is frozen (no carried update; each coast step re-detects by
one-shot re-init from the frozen trusted crop/box), and the track
re-acquires -- tracker re-initialised at the detected box -- once
the re-detection passes the lost gates against the frozen reference
for `COAST_CONFIRM_STEPS` consecutive coast steps. The frozen
reference is a trusted anchor patch, not simply the last accepted
patch: the anchor starts at the seed and advances to an accepted
patch only while that patch still agrees with it (`COAST_TRUST_MIN`
NCC), coast entry requires the last accepted patch to agree with
the anchor at the same bound, and the anchor must have been
re-verified within `COAST_TRUST_MAX_AGE_S` of the failure. A track
that has already drifted off-subject (onto the seam or a
look-alike child, say) before the failure therefore stays lost
instead of coasting on -- and relocking against -- the drifted
patch: measured on the X4 ski (file006) seam traverse, anchor agreement
breaks at 512.55 s, the anchor last advances at 512.45 s, and at the
failure sample (515.55 s) it is 3.10 s old with last-patch
agreement 0.577, against healthy anchor gaps of at most 0.30 s on
the same segment -- so that track loses lock at the seam exactly
as it did before coasting existed. A coast
episode is provisional until that relock: on cap expiry (or run end)
its samples convert to lost, exactly like a span bridging refuses.
Coast entry needs a provider that names its frame (`body_to_crop`);
a provider without one (equirectangular: no torn meridian) never
coasts, so an occlusion there stays lost. Only entry is gated on
the meridian: continuation is bounded by the cap and every relock
step must still pass the lost gates against the frozen anchor, so
an episode that continues after the crop leaves the meridian can
only extend provisional samples, never manufacture a lock.
Unbounded spans and spans wider than the cap stay lost. There is no
derived default cap: `bridge_lost_spans` requires the caller to pass
one, and no duration measured on X4 ski footage (file006) supports a 1-2 deg claim
(see `bridge_lost_spans`). The cap governs labelling and wander
segmentation only, NOT the render aim: `track_to_aim_anchors` drops
lost samples, so its consumer interpolates (yaw/pitch, via
`apply_absolute_aim`) between the bracketing accepted anchors across
a remaining lost span -- including long ones -- exactly as it would
have without bridging. Refusing to bridge therefore does not stop
the aim crossing a refused span; it keeps the span labelled lost
(wander breaks there, cert/stats report it lost) instead of
relabelling slerp samples as aim anchors.

Sources stream sequentially: providers decode forward only (requests
must be non-decreasing in t), so per-sample cost includes the stride
decodes between samples. The seed crop additionally decodes the whole
media prefix before the seed (see `TrackStats` for the split).
`.insv` random access is not a provider here; LRV/proxy renders are.
"""
from __future__ import annotations

import bisect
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

TRACK_FORMAT_KEYS = ("t", "yaw", "pitch", "conf", "lost", "bridged",
                     "coasted")
# Bridged-era rows carry no "coasted" key and load with
# coasted=False; legacy v1 rows (before bridged samples existed)
# carry neither flag key. The strict loader accepts exactly one of
# these key sets per row.
PREV_TRACK_FORMAT_KEYS = ("t", "yaw", "pitch", "conf", "lost", "bridged")
LEGACY_TRACK_FORMAT_KEYS = ("t", "yaw", "pitch", "conf", "lost")
# Confidence ceiling for bridged samples: a fixed reduced value, not
# a tracker score (no measurement exists at a bridged sample). It
# only has to sit below accepted confidences so a consumer keying on
# conf alone still ranks measured lock above interpolation.
BRIDGED_CONF = 0.5
# Confidence ceiling for coasted samples: fixed reduced value below
# BRIDGED_CONF (a coasted direction is a forward prediction with no
# bracketing measurement, so it ranks below slerp between brackets).
COAST_CONF = 0.25
# Consecutive passing one-shot re-detections (against the frozen
# trusted anchor) required to relock out of a coast episode.
COAST_CONFIRM_STEPS = 3
# Minimum NCC for an accepted patch to advance (or validate) the
# trusted coast anchor. Measured on the X4 ski (file006) seam segment
# (480-512.35 s, 324 accepted samples, all on the subject): healthy
# patches agree with the rolling anchor at >= 0.548 (median 0.93)
# and the anchor advances at least every 0.30 s. The intermittent
# off-subject excursions after 512.45 s break the chain (anchor
# agreement stays below 0.6 from 512.55 s): crops centred on each
# accepted sample's own direction show seam/sky at 512.55-513.25 s,
# back on an orange-helmet child at 513.35-513.65 s, seam edge at
# 513.75-514.85 s, and on an orange-helmet child again at
# 514.95-515.45 s, so identity among the look-alike children in
# frame cannot be verified past 512.45 s. The anchor last advances
# at 512.45 s, and at the failure sample (515.55 s) the anchor is
# 3.10 s old while the last accepted patch correlates only 0.577
# with it. 0.6 sits just above that
# failure value and below the healthy median; the age bound below
# carries the wide margin (0.30 s healthy vs 3.10 s refused). The
# healthy minimum 0.548 (< 0.6) fails to advance the anchor on only
# 2/324 samples; the age bound absorbs that (max healthy gap
# 0.30 s). The two entry conditions are belt-and-braces: on this
# footage each alone refuses entry (the NCC margin is only 0.023,
# so age carries it), and only the conjunction is pinned by tests.
# Both failure modes on healthy-but-changed appearance are
# conservative (anchor stays stale and a coast entry is refused,
# so the track goes lost rather than coasting on an unverified
# patch).
COAST_TRUST_MIN = 0.6
# Maximum age of the trusted anchor at coast entry: the anchor must
# have been re-verified against an accepted patch within this long
# before the failure. Healthy anchor gaps on the measured segment
# are at most 0.30 s at a 10 Hz stride; the refused X4 ski (file006) failure
# arrives 3.10 s after the last anchor advance. 1.0 s sits between
# the populations with roughly 3x margin on each side.
COAST_TRUST_MAX_AGE_S = 1.0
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

    A bridged sample (`bridged=True`, always `lost=False`) is not a
    measurement: its direction is the sphere slerp between the
    bracketing accepted samples (see `bridge_lost_spans`) and its
    conf is the fixed `BRIDGED_CONF` ceiling. Consumers that report
    lock quality must surface bridged spans separately
    (`bridged_spans`), never as measured lock.

    A coasted sample (`coasted=True`, always `lost=False`) is likewise
    not a measurement: its direction is the tracker's forward
    prediction (`track_subject` with `coast_max_s`) while the crop
    straddled the stitch meridian, its conf is the fixed `COAST_CONF`
    ceiling, and it survives only when the episode relocks (an
    unrelocked episode converts to lost). `coasted_spans` reports
    them separately, never as measured lock.
    """
    t: float
    yaw_deg: float
    pitch_deg: float
    conf: float
    lost: bool
    bridged: bool = False
    coasted: bool = False

    def __post_init__(self):
        if self.bridged and self.lost:
            raise ValueError(
                f"bridged sample cannot also be lost: {self!r}")
        if self.coasted and self.lost:
            raise ValueError(
                f"coasted sample cannot also be lost: {self!r}")
        if self.bridged and self.coasted:
            raise ValueError(
                f"sample cannot be both bridged and coasted: {self!r}")

    def to_dict(self):
        return {"t": float(self.t), "yaw": float(self.yaw_deg),
                "pitch": float(self.pitch_deg), "conf": float(self.conf),
                "lost": bool(self.lost), "bridged": bool(self.bridged),
                "coasted": bool(self.coasted)}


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
    sample_ms: tuple = ()        # per-sample wall ms (pooled by re-seed runs)
    n_bridged: int = 0           # slerp-bridged samples (not measured lock)
    bridged_spans: tuple = ()    # ((first_t, last_t), ...) bridged runs
    n_coasted: int = 0           # predicted samples through a coast (not measured)
    coasted_spans: tuple = ()    # ((first_t, last_t), ...) coasted runs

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
    """Write track format v1: a JSON list of {t, yaw, pitch, conf, lost,
    bridged, coasted}. Both flags are written on every row so they
    survive a round-trip: dropping one on write would silently
    upgrade a bridged/coasted span to measured lock on reload."""
    path = Path(path)
    path.write_text(json.dumps([s.to_dict() for s in samples], indent=1))
    return path


def load_track(path) -> list:
    """Load and strictly validate track format v1.

    Exactly the v1 keys (`TRACK_FORMAT_KEYS`, or the bridged-era
    6-key set without `coasted`, or the legacy 5-key set without
    either flag, both read as False), finite numbers, conf in
    [0, 1], lost/bridged/coasted real bools, no bridged+lost,
    coasted+lost or bridged+coasted row, times strictly increasing:
    a malformed or stale-format file refuses here instead of aiming
    the render at garbage.
    """
    data = json.loads(Path(path).read_text())
    if not isinstance(data, list):
        raise ValueError(f"subject track {path}: top level must be a list")
    out, prev_t = [], None
    for i, row in enumerate(data):
        if not isinstance(row, dict) or set(row) not in (set(TRACK_FORMAT_KEYS),
                                                         set(PREV_TRACK_FORMAT_KEYS),
                                                         set(LEGACY_TRACK_FORMAT_KEYS)):
            raise ValueError(
                f"subject track {path} sample {i}: keys must be exactly "
                f"{sorted(TRACK_FORMAT_KEYS)} (or bridged-era {sorted(PREV_TRACK_FORMAT_KEYS)} or legacy {sorted(LEGACY_TRACK_FORMAT_KEYS)}), got {sorted(row) if isinstance(row, dict) else type(row).__name__}")
        t, yaw, pitch, conf, lost = (row["t"], row["yaw"], row["pitch"],
                                     row["conf"], row["lost"])
        bridged = row.get("bridged", False)
        coasted = row.get("coasted", False)
        if type(lost) is not bool:
            raise ValueError(f"subject track sample {i}: lost must be bool, got {lost!r}")
        if type(bridged) is not bool:
            raise ValueError(f"subject track sample {i}: bridged must be bool, got {bridged!r}")
        if type(coasted) is not bool:
            raise ValueError(f"subject track sample {i}: coasted must be bool, got {coasted!r}")
        if bridged and lost:
            raise ValueError(f"subject track sample {i}: bridged and lost both set")
        if coasted and lost:
            raise ValueError(f"subject track sample {i}: coasted and lost both set")
        if bridged and coasted:
            raise ValueError(f"subject track sample {i}: bridged and coasted both set")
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
                               lost=bool(lost), bridged=bool(bridged),
                               coasted=bool(coasted)))
    return out


def track_to_aim_anchors(samples, start=0.0):
    """V1 samples -> absolute-aim anchors [(t, yaw_deg, pitch_deg)].

    Lost samples carry no anchor (their angles are hold-last
    placeholders); accepted, bridged and coasted samples do
    (bridged directions are sphere-slerp interpolations, see
    `bridge_lost_spans`; coasted directions are forward predictions
    validated by the episode's relock). Accepted yaw is unwrapped
    along the accepted series so a seam-crossing track interpolates the short
    way in the aim. Anchor times are clip-relative (v1 media time
    minus `start`, the clip start on the media clock), matching the
    absolute-aim track contract `_apply_world_aim_anchors` consumes.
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


def _runs(samples, flag):
    spans, start, last = [], None, None
    for s in samples:
        if flag(s):
            if start is None:
                start = s.t
            last = s.t
        elif start is not None:
            spans.append((start, last))
            start = None
    if start is not None:
        spans.append((start, last))
    return spans


def bridged_spans(samples):
    """[(first_bridged_t, last_bridged_t), ...] runs of bridged samples."""
    return _runs(samples, lambda s: s.bridged)


def coasted_spans(samples):
    """[(first_coasted_t, last_coasted_t), ...] runs of coasted samples."""
    return _runs(samples, lambda s: s.coasted)


def _slerp_dir(a, b, frac):
    """Great-circle interpolation between unit directions `a` and `b`.

    Vector slerp, not yaw/pitch lerp: near a pole a yaw lerp swings
    wildly while the direction barely moves, and across the +-180
    seam a raw yaw lerp goes the long way. Identical endpoints return
    `a`; antipodal endpoints (sin(theta) ~ 0 with theta near pi) take
    a deterministic great circle through the axis least aligned with
    `a`, since the short way is not unique there.
    """
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    a = a / max(float(np.linalg.norm(a)), 1e-300)
    b = b / max(float(np.linalg.norm(b)), 1e-300)
    f = float(frac)
    dot = float(np.clip(a @ b, -1.0, 1.0))
    theta = math.acos(dot)
    sin_theta = math.sin(theta)
    if sin_theta < 1e-9:
        if dot > 0:
            return a
        axis = np.eye(3)[int(np.argmin(np.abs(a)))]
        mid = np.cross(a, axis)
        mid = mid / max(float(np.linalg.norm(mid)), 1e-300)
        orth = np.cross(mid, a)
        d = math.cos(f * math.pi) * a + math.sin(f * math.pi) * orth
        return d / max(float(np.linalg.norm(d)), 1e-300)
    d = (math.sin((1.0 - f) * theta) / sin_theta) * a \
        + (math.sin(f * theta) / sin_theta) * b
    return d / max(float(np.linalg.norm(d)), 1e-300)


def bridge_lost_spans(samples, max_gap_s):
    """Offline-bridge bounded lost spans by WORLD-direction slerp.

    A lost run bracketed by non-lost samples on both sides (accepted
    or already bridged) whose bracket interval (right.t - left.t)
    is at most `max_gap_s` is replaced sample-for-sample: each lost
    sample takes the sphere slerp between the bracketing WORLD
    directions at its time fraction, marked `bridged=True`,
    `lost=False`, conf=`BRIDGED_CONF`. Leading/trailing lost runs
    (unbounded: no measurement on one side) and runs wider than the
    cap stay lost, unchanged. Coasted samples are not lost, so a
    relocked coast span is untouched (its bracket may itself be a
    coasted, predicted direction when a lost run abuts an episode).
    The input list is not mutated.

    `max_gap_s` is required -- there is no default, because no
    duration measured on real footage supports one. On X4 ski footage (file006),
    straight slerp over brackets of 5 s sits a median 13 deg /
    p95 38 deg from the 30 Hz reference track, over 2 s brackets
    median 5.8 / p95 22.8 deg, and even over 0.5 s brackets median
    1.55 / p95 7.4 deg -- against the 1-2 deg accuracy this change
    would need to claim, not even the shortest of those is
    defensible as a default. The cap
    is a caller policy knob: a caller who bridges knows the path
    shape (e.g. a synthetic slerp-shaped fixture, or re-seeds they
    measured) and accepts the residual they measured for their
    footage. Bridged spans are always reported separately
    (`bridged_spans`) so the approximation is never passed off as
    measured lock.

    This is an offline render-time labelling policy, not a tracker
    behaviour and not an aim gate: tracking is forward-only and
    stays lost once lost. Bridging asserts that the two bracketing
    measurements bound the same subject's path closely enough in
    time for a great-circle chord to be a better aim than a segment
    break. It cannot create that evidence: a wide bracket (the
    X4 ski seam traverse (file006) measured at 24.6 s between the 480 seed's
    last accepted sample and a 540 re-seed, endpoints 102 deg
    apart) stays lost under any cap a caller could defend from the
    residuals above, and on that footage the WORLD path curves at
    tens of deg/s. Crucially, refusing a span does NOT keep the
    render aim off it: `track_to_aim_anchors` drops lost samples,
    so the aim consumer interpolates (yaw/pitch, via
    `apply_absolute_aim`) between the bracketing accepted anchors
    across the refused span anyway. The cap governs labelling
    (bridged vs lost, hence wander segmentation and cert/stats
    reporting), not whether the aim crosses the span.
    """
    if not (math.isfinite(float(max_gap_s)) and float(max_gap_s) > 0):
        raise ValueError(f"max_gap_s must be positive and finite, got {max_gap_s!r}")
    max_gap_s = float(max_gap_s)
    samples = list(samples)
    if any(b.t <= a.t for a, b in zip(samples, samples[1:])):
        raise ValueError("samples must be strictly increasing in t")
    out = list(samples)
    i = 0
    n = len(samples)
    while i < n:
        if not samples[i].lost:
            i += 1
            continue
        j = i
        while j < n and samples[j].lost:
            j += 1
        # Lost run is samples[i:j]; bracketed iff i > 0 and j < n.
        if i > 0 and j < n:
            left, right = samples[i - 1], samples[j]
            if not left.lost and not right.lost \
                    and right.t - left.t <= max_gap_s + 1e-9:
                a = yaw_pitch_to_dir(left.yaw_deg, left.pitch_deg)
                b = yaw_pitch_to_dir(right.yaw_deg, right.pitch_deg)
                ref_yaw = float(left.yaw_deg)
                for k in range(i, j):
                    s = samples[k]
                    frac = (s.t - left.t) / (right.t - left.t)
                    wy, wp = dir_to_yaw_pitch(_slerp_dir(a, b, frac))
                    wy = _unwrap_near(float(wy), ref_yaw)
                    ref_yaw = float(wy)
                    out[k] = TrackSample(t=s.t, yaw_deg=float(wy),
                                         pitch_deg=float(wp),
                                         conf=BRIDGED_CONF, lost=False,
                                         bridged=True)
        i = j
    return out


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


def body_to_crop_for_profile(profile):
    """BODY -> provider-frame signed permutation for a camera profile.

    BODY is the attitude frame of `subject_coords.body_attitudes` (the
    measured axis map aligns it with the rendered sphere: `calibration.
    discover` fits the map against sphere-render motion). The provider
    frame is the LRV lens frame: +z along the LEFT lens axis, +x along
    that lens's pixel-right, +y up-in-lens (Insta360 LRV left half is
    the second INSV stream).

    Measured on a synthetic dual-stream split rendered through the
    dfisheye path and confirmed on real X4 flag pixels: vf_v360's
    dfisheye faces sphere +z toward the SECOND stacked input. With
    the rear-first stack [stream1, stream0] that is stream0 -- the
    opposite lens from the LRV-left/provider +z -- and sphere +x is
    provider -x: the frames differ by diag(-1, 1, -1) (180 deg about
    the up axis). Front-first stacks and every non-dfisheye profile
    keep the frames aligned (identity). Returns a (3, 3) float array;
    orthogonal, so its transpose is its inverse.
    """
    lens = getattr(profile, "lens", None)
    proj = getattr(lens, "projection", None) or getattr(profile,
                                                        "projection", None)
    stack = getattr(lens, "stack_order", None) or getattr(profile,
                                                          "stack_order", None)
    if proj == "dfisheye" and stack == "rear_first":
        return np.diag([-1.0, 1.0, -1.0])
    return np.eye(3)


def lens_pixel_body_dir(px, py, circle, half_fov_deg, *, body_to_crop):
    """Left-lens pixel -> BODY direction (seed from an LRV pixel).

    `circle` is the left lens circle `(cx, cy, r)` in left-half pixel
    coordinates; the equidistant inverse gives the provider-frame
    direction (right = +x, up = +y, axis = +z), which `body_to_crop`
    (see `body_to_crop_for_profile`) maps back to BODY. Required
    keyword with no default: identity must be passed explicitly for
    front-first synthetics -- an identity default here is the
    seed-side twin of the `DualFisheyeVideoCrops` default removed
    for the same reason (a rear-first caller that forgets the
    conversion silently seeds the antipode).
    """
    cx, cy, r = circle
    ox, oy = float(px) - float(cx), float(py) - float(cy)
    rho = max(float(np.hypot(ox, oy)), 1e-9)
    inc = rho / float(r) * math.radians(float(half_fov_deg))
    s = math.sin(inc) / rho
    d = np.array([ox * s, -oy * s, math.cos(inc)])
    return np.asarray(body_to_crop, float).T @ d


def lens_pixel_box_size_deg(box_side_px, circle, half_fov_deg):
    """Native lens-px square side -> angular size (deg) at the centre.

    Equidistant focal length `f_eq = r / radians(half_fov_deg)` px per
    radian. Under the equidistant inverse in `lens_pixel_body_dir`,
    incidence grows linearly with radius (`rho / f_eq`), so the two
    opposite edges of a centred box subtend `side / f_eq` between
    their rays -- not the rectilinear `2*atan(side / (2*f_eq))`. The
    side must be in NATIVE lens pixels (the frame `circle` lives in):
    pixels measured in a rendered crop are a different unit (crop px
    per radian is the crop focal length, not `f_eq`), and feeding
    crop pixels through `f_eq` inflates the size into a whole-crop
    box that tracks mostly background.
    """
    side = float(box_side_px)
    r = float(circle[2])
    if not (math.isfinite(side) and side > 0):
        raise ValueError(f"box side must be positive: {box_side_px!r}")
    if not (math.isfinite(r) and r > 0 and float(half_fov_deg) > 0):
        raise ValueError(f"lens circle/field invalid: {circle!r} "
                         f"half_fov_deg={half_fov_deg!r}")
    f_eq = r / math.radians(float(half_fov_deg))
    return float(math.degrees(side / f_eq))


def seed_from_lens_pixel(t, px, py, circle, half_fov_deg, *, body_to_crop,
                         t_stamps, q_w, size_deg):
    """Lens pixel at media time `t` -> WORLD `TrackSeed`.

    The pixel is converted to a BODY direction
    (`lens_pixel_body_dir`), the attitude at `t` is slerped from
    `(t_stamps, q_w)` (`subject_coords.sample_attitude` -- never a
    nearest-sample lookup, which silently picks one endpoint of the
    bracketing interval), and the direction is rotated to WORLD.
    `t_stamps`/`q_w` must carry the sync offset the render applies
    (see `track_subject`). `size_deg` is the seed box angular size,
    e.g. from `lens_pixel_box_size_deg` for a native-px box measured
    at the pixel.
    """
    d_body = lens_pixel_body_dir(px, py, circle, half_fov_deg,
                                 body_to_crop=body_to_crop)
    d_world = body_dir_to_world_dir(
        d_body, sample_attitude(t_stamps, q_w, float(t)))
    yaw, pitch = dir_to_yaw_pitch(d_world)
    return TrackSeed(t=float(t), world_yaw_deg=float(yaw),
                     world_pitch_deg=float(pitch), size_deg=float(size_deg))


class DualFisheyeVideoCrops(_SequentialVideoCrops):
    """Rectilinear crops from a dual-fisheye (LRV) frame, both lenses.

    The frame is two square lens images side by side.
    Each lens is equidistant about its own circle (fitted on the first
    frame via `factory.fit_lens_circle`, or supplied as `(cx, cy, r)`
    per half). Lens axes follow `render.sphere_maps.lens_to_sphere`
    in the PROVIDER frame: left lens pixel right = +x, down = -y,
    axis +z; right lens pixel right = -x, down = -y, axis -z. Centre
    arguments are BODY directions (the attitude frame); they are
    converted to the provider frame by `body_to_crop`, a required
    argument with no default: identity when the frames coincide,
    `body_to_crop_for_profile` otherwise. There is deliberately no
    identity default -- assuming the frames coincide on a rear-first
    X4 puts the crop centre diametrically opposite the requested BODY
    direction, and a forgotten argument must fail loudly instead.
    A crop pixel renders from the left lens when its provider z >= 0
    and from the right lens otherwise, so a crop straddling the +-90
    deg stitch meridian (the front/back seam) renders continuously
    from both halves instead of clipping at one lens rim.
    """

    def __init__(self, path, t0=0.0, lens_circles=None,
                 half_fov_deg=LRV_HALF_FOV_DEG, *, body_to_crop):
        super().__init__(path, t0=t0)
        self._lens_circles = lens_circles
        self._half_fov_rad = tuple(math.radians(float(v))
                                   for v in half_fov_deg)
        m = np.asarray(body_to_crop, float)
        if m.shape != (3, 3) or not np.allclose(m @ m.T, np.eye(3),
                                                atol=1e-6):
            raise ValueError(
                "body_to_crop must be an orthogonal 3x3 signed "
                f"permutation, got shape {m.shape}")
        self.body_to_crop = m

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
        # Centre arrives in BODY; lens sampling is in the provider
        # frame, so convert before building rays (identity-safe).
        d_body = yaw_pitch_to_dir(float(centre_yaw_body_deg),
                                  float(centre_pitch_body_deg))
        cyaw, cpitch = dir_to_yaw_pitch(self.body_to_crop @ d_body)
        frame = self._advance(float(t))
        circles = self._circles(frame)
        hw = frame.shape[1] // 2
        rays = _crop_ray_grid(crop_hw, crop_fov_deg,
                              float(cyaw), float(cpitch))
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


def _seed_template(crop, box):
    """Grey seed-box patch for rival matching, or None if unusable.

    A flat (zero-variance) patch cannot be template-matched (the
    correlation is undefined there), and a patch that does not fit
    the crop has no rival map at all; both skip the ambiguity gate
    rather than guessing.
    """
    h, w = crop.shape[:2]
    x, y, bw, bh = (int(round(float(v))) for v in box)
    if bw < 8 or bh < 8 or x < 0 or y < 0 or x + bw > w or y + bh > h:
        return None
    patch = crop[y:y + bh, x:x + bw]
    gray = patch if patch.ndim == 2 else cv2.cvtColor(
        patch, cv2.COLOR_BGR2GRAY)
    return gray if float(gray.std()) > 0.0 else None


def _rival_template_match(crop, template, box):
    """(rival, own_peak, rival_dist_w, saddle_drop) for the seed template.

    `own_peak` is the best template correlation within 0.75 template
    widths of the candidate box centre (the tracked patch's own
    match). `rival` is the best correlation that is a distinct local
    peak of the correlation map and more than 0.75 template widths
    from the candidate centre. `saddle_drop` is how far the
    correlation falls from the lower of the two peaks to the lowest
    point on the straight line between them: a rival *subject* is a
    separate patch, so the correlation must collapse between the two
    patches; a smooth shoulder of the tracked match (a shifted copy
    of a smooth patch still correlates highly, with no valley) has
    drop ~0 and is not a rival. `rival_dist_w` is in template
    widths. None when the template cannot be matched.
    """
    if template is None:
        return None
    th, tw = template.shape[:2]
    h, w = crop.shape[:2]
    if tw < 8 or th < 8 or tw > w or th > h:
        return None
    gray = crop if crop.ndim == 2 else cv2.cvtColor(
        crop, cv2.COLOR_BGR2GRAY)
    m = cv2.matchTemplate(gray, template, cv2.TM_CCOEFF_NORMED)
    m = np.nan_to_num(m, nan=0.0, posinf=0.0, neginf=0.0)
    bx, by, bw, bh = (float(v) for v in box)
    bcx, bcy = bx + bw / 2, by + bh / 2
    ys, xs = np.mgrid[0:m.shape[0], 0:m.shape[1]]
    dist = np.hypot(xs + tw / 2 - bcx, ys + th / 2 - bcy)
    own_idx = np.unravel_index(
        int(np.argmax(np.where(dist <= 0.75 * tw, m, -9.0))), m.shape)
    own_peak = float(m[own_idx])
    radius = max(2, tw // 4)
    kernel = np.ones((2 * radius + 1, 2 * radius + 1), np.uint8)
    local_peak = m >= cv2.dilate(m, kernel) - 1e-12
    rival_map = np.where(local_peak & (dist > 0.75 * tw), m, -9.0)
    idx = np.unravel_index(int(np.argmax(rival_map)), rival_map.shape)
    rival = float(rival_map[idx])
    n = max(2, int(np.hypot(idx[1] - own_idx[1],
                            idx[0] - own_idx[0])) + 1)
    saddle = min(
        float(m[int(round(own_idx[0] + (idx[0] - own_idx[0]) * k / (n - 1))),
              int(round(own_idx[1] + (idx[1] - own_idx[1]) * k / (n - 1)))])
        for k in range(n))
    return rival, own_peak, float(dist[idx]) / tw, min(own_peak, rival) - saddle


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
                  max_step_deg=35.0, appearance_min=-0.15,
                  rival_match_min: float | None = 0.70,
                  rival_tie_margin=0.25,
                  rival_max_dist_w=1.5, rival_saddle_min=0.5,
                  coast_max_s=None):
    """Track the seeded subject over `sample_times` (ascending, >= seed.t).

    Prediction is the last accepted WORLD direction (recentre on the
    last measurement), plus a rate-gated velocity term: a rate
    measured over a >=0.4 s accepted baseline (0.5 s lookback; a
    smoothing choice, not a gated invariant -- a 0.05/0.1 s
    baseline variant passes the same synthetic gates) extrapolates
    the crop centre only when it clears 8 deg/s and the ego rate
    clears 100 deg/s (a whip), clamped to +-5 deg per step.
    Per-sample velocity was rejected (jitter feeds back into the
    crop centre during ego-motion spikes, and ungated extrapolation
    delays occlusion detection and crosses merges -- see the
    occlusion and crossing gates in the tests); the gates keep
    genuine fast subject motion during whips, which an offset error
    otherwise turns into a lost lock.
    The prediction is converted to the BODY crop centre at each
    sample time through the attitude there -- ego rotation is
    removed by the conversion. The caller must build
    `q_w` with the same sync offset the render uses (the measured
    sync offset for the job); a producer/render offset mismatch shows
    up as a false step during ego-motion whips.

    Lost gates, in order: update failure, tracking score below
    `conf_min`, unrecoverable box, appearance collapse (blurred-patch
    NCC against the last accepted patch below `appearance_min`), the
    centre-step sanity bound (box centre more than `max_step_deg`
    from the crop centre), and identity ambiguity (a rival patch
    matching the seed template at `rival_match_min` or better, within
    `rival_tie_margin` of the tracked patch's own template peak,
    within `rival_max_dist_w` template widths of the tracked centre,
    and separated from the tracked peak by a correlation saddle drop
    of at least `rival_saddle_min`; `rival_match_min=None` disables
    this gate).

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

    The ambiguity gate exists because none of the gates above fire
    when a second, same-appearance subject crosses the tracked one:
    the two patches merge gradually, so the NCC against the last
    accepted patch never deep-collapses, the score stays ~0.99, and
    the tracker box follows the other subject out of the crossing
    (measured on a synthetic same-texture crossing: 0 lost samples,
    error against the seeded subject reaching 40 deg while the error
    against the crossing subject stays under 1 deg). The gate does
    not try to tell the two patches apart -- appearance cannot --
    it declares the sample lost when a rival patch matches the seed
    template about as well as the tracked patch and sits within
    `rival_max_dist_w` widths, i.e. when the patches are about to
    merge and identity is about to become unknowable; identity is
    then re-established only by a manual re-seed. The saddle-drop
    condition is what makes "rival patch" mean a separate patch: a
    shifted copy of a smooth patch correlates ~0.99 with the seed
    template at a fraction of a width away, but the correlation
    between the two peaks never falls (measured saddle drop
    0.00-0.03 on a smooth-gradient crop), while two real patches
    separated by background collapse it (measured drop 0.93-1.08
    between the crossing peaks, 0.5 default between the
    populations). Measured rival populations on this code path: the
    synthetic crossing rival reaches 0.74-0.86 at 0.8-1.4 widths
    before the merge and the single-subject synthetic scenes stay
    at or below 0.24, while on the real reference segment the rival
    correlation stays at or below 0.60 over 240 samples (background
    patches), so the 0.70 default sits between the healthy and
    crossing populations the same way the appearance bound above
    does. That real validation is ONE segment: the 0.60 headroom
    against the 0.70 default comes from a single real clip, and a
    crowded slope or repeated texture (fences, gates, matching team
    kit) could still false-lost on footage unlike it -- the threshold
    is not tuned to that one segment's clip point, and no second
    real segment has been measured yet. A box-size gate was
    measured and rejected for this job: the crossing union box
    grows to 1.8x the seed width, but the healthy real tracker box
    already reaches 1.52x its seed width over the reference
    segment, so no width bound separates them.

    `provider.crop(t, yaw_body, pitch_body, crop_hw, crop_fov_deg)`
    must render the rectilinear crop centred on that BODY direction at
    media time t; requests are in increasing t (streaming providers
    decode forward only).

    Coasting (`coast_max_s`, default None = disabled, behaviour
    unchanged): a lost-gate failure while the crop straddles the
    provider's stitch meridian (crop centre within the crop's
    half-diagonal angle of the provider-frame z=0 rim plane; requires
    `provider.body_to_crop`) opens a coast episode instead of ending
    the track, provided the frozen reference is trusted (below).
    Samples are emitted at `predicted_world(t)` --
    accepted frozen at episode entry, so hold or the rate-gated
    velocity term above, saturating at its +-5 deg clamp -- marked
    `coasted=True` at `COAST_CONF`. The Nano template is frozen: no
    carried update runs during the episode; each coast step
    re-detects by one-shot re-init of the tracker from the frozen
    trusted crop/box and a single update on the predicted crop,
    gated exactly like a tracked sample but against the frozen
    trusted patch signature. `COAST_CONFIRM_STEPS` consecutive
    passing re-detections relock: the tracker is re-initialised at
    the detected box (reacquire with the post-crossing appearance)
    and normal tracking resumes; the episode's provisional samples
    stay coasted. Without a relock within `coast_max_s` the episode
    converts to lost (hold-last angles, conf 0) and the track is
    terminally lost, as is a run that ends mid-episode. A later
    straddling failure after a relock opens a fresh episode against
    the then-current trusted anchor. An occluder that merely looks like
    the subject cannot relock on the frozen signature alone -- it
    must also pass the score/step/rival gates -- and providers that
    do not name their frame never coast, so the occlusion paths
    measured above stay lost there by construction.

    The frozen reference is a trusted anchor, maintained only when
    coasting is enabled: it starts at the seed patch and advances to
    an accepted patch only while that patch correlates with the
    current anchor at `COAST_TRUST_MIN` or better. Coast entry
    additionally requires the last accepted patch to correlate with
    the anchor at the same bound and the anchor to have been
    re-verified within `COAST_TRUST_MAX_AGE_S` of the failure, and
    the episode freezes the anchor's crop/box/signature -- so a
    last accepted patch that has already drifted off the subject
    (onto the seam or a look-alike child, say) refuses entry and
    the track goes lost at the failure sample, instead of relocking
    against the drifted patch and reporting measured lock on the
    wrong target. Only entry is meridian-gated; continuation off
    the meridian is bounded by the cap and the frozen-signature
    relock gates (see the module docstring).
    """
    times = [float(t) for t in sample_times]
    if not times or any(b <= a for a, b in zip(times, times[1:])):
        raise ValueError("sample_times must be strictly increasing")
    if coast_max_s is not None and not (
            math.isfinite(float(coast_max_s)) and float(coast_max_s) > 0):
        raise ValueError(
            f"coast_max_s must be positive and finite or None, got {coast_max_s!r}")
    coast_max_s = None if coast_max_s is None else float(coast_max_s)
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
    template = _seed_template(seed_crop, box)
    # Trusted coast anchor: starts at the seed patch and advances
    # only to accepted patches that still agree with it (see the
    # coasting docstring). Maintained only when coasting is enabled,
    # so the disabled path is unchanged.
    trust_sig, trust_crop, trust_box = last_sig, seed_crop, box
    trust_t = float(seed.t)

    accepted = [(seed.t, float(seed.world_yaw_deg), float(seed.world_pitch_deg))]
    accepted_times = [float(seed.t)]
    samples = [TrackSample(t=float(seed.t), yaw_deg=float(seed.world_yaw_deg),
                           pitch_deg=float(seed.world_pitch_deg), conf=1.0,
                           lost=False)]
    lost = False
    sample_ms = []
    last_crop, last_box = seed_crop, box
    coast = None   # active episode dict; provisional samples in `samples`
    _half_diag_deg = float(np.degrees(np.arctan(
        math.sqrt(2.0) * math.tan(math.radians(crop_fov_deg) / 2.0))))

    def predicted_world(t):
        _t, y, p = accepted[-1]
        # Rate-gated velocity extrapolation: hold-last-world misses a
        # genuinely moving subject during fast ego motion, but a
        # per-sample velocity feeds back on jitter, delays occlusion
        # detection, and carries the crop centre past a crossing
        # merge. Extrapolate only a rate measured over a >=0.4 s
        # accepted baseline when it clears 8 deg/s (genuine motion,
        # not jitter) AND the ego rate at the last accepted sample
        # clears 100 deg/s (a whip, where offset error turns subject
        # motion into a lost lock), clamped to +-5 deg per step.
        # The 0.5 s lookback is a smoothing choice, not a gated
        # invariant: a 0.05/0.1 s baseline variant passes the same
        # gates on smooth synthetic motion (measured), so no
        # short-baseline failure is claimed for it -- jitter
        # robustness on real footage is the reason for the longer
        # baseline, and the falsifiers that matter are the
        # no-velocity whip gate and the ungated occlusion/crossing
        # gates in the tests.
        i = bisect.bisect_right(accepted_times, _t - 0.5) - 1
        t0, y0, p0 = accepted[i] if i >= 0 else accepted[0]
        dt_base = _t - t0
        if dt_base >= 0.4 and t > _t:
            vy = float(np.clip((y - y0) / dt_base, -30.0, 30.0))
            vp = float(np.clip((p - p0) / dt_base, -30.0, 30.0))
            if max(abs(vy), abs(vp)) >= 8.0:
                ta = max(float(t_stamps[0]), _t - 0.05)
                tb = min(float(t_stamps[-1]), _t + 0.05)
                if tb > ta:
                    qa = sample_attitude(t_stamps, q_w, ta)
                    qb = sample_attitude(t_stamps, q_w, tb)
                    dot = abs(float(np.clip(qa @ qb, -1.0, 1.0)))
                    ego_rate = float(np.degrees(
                        2.0 * np.arccos(min(dot, 1.0)))) / (tb - ta)
                else:
                    ego_rate = 0.0
                if ego_rate >= 100.0:
                    step = t - _t
                    y = y + float(np.clip(vy * step, -5.0, 5.0))
                    p = p + float(np.clip(vp * step, -5.0, 5.0))
        return y, p

    def _measure_world(tbox, crop_dir_body, t):
        """Box centre -> WORLD yaw/pitch + centre-step angle (deg)."""
        bx, by, bw, bh = (float(v) for v in tbox)
        # The crop was rendered in the provider frame (centre
        # converted by the provider); measure the box ray there
        # and rotate it back to BODY (orthogonal: inverse = T).
        _m = np.asarray(getattr(provider, "body_to_crop", np.eye(3)),
                        float)
        _cyaw, _cpitch = dir_to_yaw_pitch(_m @ crop_dir_body)
        _ray_prov = rectilinear_pixel_ray(
            bx + bw / 2, by + bh / 2, crop_hw[1], crop_hw[0],
            crop_fov_deg, float(_cyaw), float(_cpitch))
        _centre_body = _ray_prov @ _m
        _world = body_dir_to_world_dir(
            _centre_body, sample_attitude(t_stamps, q_w, t))
        _wy, _wp = dir_to_yaw_pitch(_world)
        return (float(_unwrap_near(float(_wy), accepted[-1][1])),
                float(_wp),
                _angle_between_deg(_centre_body, crop_dir_body))

    def _rival_lost(crop, tbox):
        if rival_match_min is None:
            return False
        rival = _rival_template_match(crop, template, tbox)
        if rival is None:
            return False
        rival_score, own_peak, rival_dist_w, saddle_drop = rival
        return (rival_score >= rival_match_min
                and rival_score >= own_peak - rival_tie_margin
                and rival_dist_w <= rival_max_dist_w
                and saddle_drop >= rival_saddle_min)

    def _straddles_meridian(crop_dir_body):
        _m = getattr(provider, "body_to_crop", None)
        if _m is None:
            return False
        _z = abs(float((np.asarray(_m, float) @ crop_dir_body)[2]))
        return float(np.degrees(np.arcsin(min(_z, 1.0)))) <= _half_diag_deg

    def _expire_coast():
        _hy, _hp = accepted[-1][1], accepted[-1][2]
        for _idx in coast["indices"]:
            _sm = samples[_idx]
            samples[_idx] = TrackSample(t=_sm.t, yaw_deg=_hy,
                                        pitch_deg=_hp, conf=0.0,
                                        lost=True)

    for t in times:
        if t <= seed.t + 1e-9:
            continue                      # the seed sample covers seed.t
        t_start = time.perf_counter()
        pred_yaw_w, pred_pitch_w = predicted_world(t)
        # Crop centre for THIS sample, in BODY at t (the provider
        # converts it to its own frame; the box ray below converts
        # back, so both stay in BODY at t).
        crop_yb, crop_pb, crop_dir_body = body_yaw_pitch(
            pred_yaw_w, pred_pitch_w, t)
        crop = provider.crop(t, crop_yb, crop_pb, crop_hw, crop_fov_deg)
        hold_yaw, hold_pitch = accepted[-1][1], accepted[-1][2]
        if lost:
            samples.append(TrackSample(t=t, yaw_deg=hold_yaw,
                                       pitch_deg=hold_pitch, conf=0.0,
                                       lost=True))
            sample_ms.append((time.perf_counter() - t_start) * 1000.0)
            continue
        if coast is not None:
            if t - coast["start_t"] > coast_max_s:
                _expire_coast()
                coast = None
                lost = True
                samples.append(TrackSample(t=t, yaw_deg=hold_yaw,
                                           pitch_deg=hold_pitch, conf=0.0,
                                           lost=True))
                sample_ms.append((time.perf_counter() - t_start) * 1000.0)
                continue
            # Frozen-template re-detection: re-init from the frozen
            # trusted crop/box and one update; no template or
            # search state is carried between coast steps.
            tracker.init(coast["crop"], coast["box"])
            ok, tbox = tracker.update(crop)
            score = _tracking_score(tracker)
            sig = _patch_signature(crop, tbox) if ok else None
            passes = False
            wy = wp = None
            if (ok and score >= conf_min and sig is not None
                    and _ncc(sig, coast["sig"]) >= appearance_min):
                wy, wp, _off = _measure_world(tbox, crop_dir_body, t)
                if _off <= max_step_deg and not _rival_lost(crop, tbox):
                    passes = True
            if passes:
                coast["streak"] += 1
                if coast["streak"] >= COAST_CONFIRM_STEPS:
                    # Reacquire with the post-crossing appearance.
                    tracker.init(crop, tbox)
                    last_sig = sig
                    last_crop, last_box = crop, tbox
                    if (coast_max_s is not None
                            and _ncc(sig, trust_sig) >= COAST_TRUST_MIN):
                        trust_sig, trust_crop, trust_box = sig, crop, tbox
                        trust_t = float(t)
                    accepted.append((t, wy, wp))
                    accepted_times.append(float(t))
                    samples.append(TrackSample(
                        t=t, yaw_deg=wy, pitch_deg=wp,
                        conf=float(np.clip(score, 0.0, 1.0)), lost=False))
                    coast = None
                    sample_ms.append(
                        (time.perf_counter() - t_start) * 1000.0)
                    continue
            else:
                coast["streak"] = 0
            samples.append(TrackSample(t=t, yaw_deg=pred_yaw_w,
                                       pitch_deg=pred_pitch_w,
                                       conf=COAST_CONF, lost=False,
                                       coasted=True))
            coast["indices"].append(len(samples) - 1)
            sample_ms.append((time.perf_counter() - t_start) * 1000.0)
            continue
        ok, tbox = tracker.update(crop)
        score = _tracking_score(tracker)
        conf = float(np.clip(score, 0.0, 1.0)) if ok else 0.0
        sig = _patch_signature(crop, tbox) if ok else None
        reason_lost = (not ok or score < conf_min or sig is None
                       or _ncc(sig, last_sig) < appearance_min)
        wy = wp = None
        if not reason_lost:
            wy, wp, _off = _measure_world(tbox, crop_dir_body, t)
            if _off > max_step_deg:
                reason_lost = True
        if not reason_lost and _rival_lost(crop, tbox):
            reason_lost = True
        if reason_lost:
            if (coast_max_s is not None and _straddles_meridian(
                    crop_dir_body)
                    and float(t) - trust_t <= COAST_TRUST_MAX_AGE_S
                    and _ncc(last_sig, trust_sig) >= COAST_TRUST_MIN):
                # Freeze the trusted anchor, not the last accepted
                # patch: entry already verified the two agree, and
                # the anchor cannot have drifted past its last
                # agreeing update.
                coast = {"start_t": float(t), "indices": [len(samples)],
                         "sig": trust_sig, "crop": trust_crop,
                         "box": trust_box, "streak": 0}
                samples.append(TrackSample(t=t, yaw_deg=pred_yaw_w,
                                           pitch_deg=pred_pitch_w,
                                           conf=COAST_CONF, lost=False,
                                           coasted=True))
            else:
                lost = True
                samples.append(TrackSample(t=t, yaw_deg=hold_yaw,
                                           pitch_deg=hold_pitch, conf=conf,
                                           lost=True))
        else:
            accepted.append((t, wy, wp))
            accepted_times.append(float(t))
            last_sig = sig
            last_crop, last_box = crop, tbox
            if (coast_max_s is not None
                    and _ncc(sig, trust_sig) >= COAST_TRUST_MIN):
                trust_sig, trust_crop, trust_box = sig, crop, tbox
                trust_t = float(t)
            samples.append(TrackSample(t=t, yaw_deg=wy,
                                       pitch_deg=wp, conf=conf,
                                       lost=False))
        sample_ms.append((time.perf_counter() - t_start) * 1000.0)
    if coast is not None:
        _expire_coast()
        coast = None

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
        seed_prefix_ms=float(seed_prefix_ms),
        sample_ms=tuple(float(v) for v in sample_ms),
        n_coasted=sum(1 for s in samples if s.coasted),
        coasted_spans=tuple(coasted_spans(samples)))
    return TrackResult(samples=samples, stats=stats)


def join_track_segments(segments, sample_times=None, *, bridge_max_gap_s=None):
    """Join per-seed v1 segments into one v1 track, gaps explicit.

    Segments must be in time order, each strictly increasing, and
    non-overlapping (last t of one before first t of the next); a
    malformed join refuses instead of silently interleaving two
    identities. Every boundary between segments is an identity break
    by construction: the last sample of each segment but the last is
    marked lost (its yaw/pitch kept, conf 0.0) unless it already is
    lost, so a seed boundary is visible in `lost_spans` -- and thus
    in the `--subject-track` cert spans and the aim consumer's spans
    -- whatever the seam step. This is unconditional rather than a
    step-size test: v1 carries no seed-time key (the strict loader
    rejects extra keys, so recording seed times is a format break),
    `lost` is the break signal consumers already surface, and a
    step threshold would leave small-step identity switches (a
    mid-lock re-seed on a nearby wrong subject, or to correct drift)
    invisible as continuous lock. The cost is one accepted sample
    per manual re-seed. When `sample_times` (the stride grid the
    segments were tracked on) is given, every grid time inside the
    joined span that no segment carries becomes a lost gap sample
    holding the last preceding sample's yaw/pitch (conf 0.0) -- a gap
    is reported as lost samples a consumer can see in `lost_spans`,
    never smoothed over as continuous lock. Grid times outside the
    joined span are the caller's to account for, not invented here.

    `bridge_max_gap_s` (default None = no bridging) opts into
    `bridge_lost_spans` on the joined track: lost spans bracketed by
    accepted samples within the cap become bridged samples
    (slerp, `bridged=True`, reduced conf, reported by
    `bridged_spans`). Bridging asserts both sides are the same
    subject, so enable it only for same-subject re-seeds; the
    default preserves the identity-break marking above exactly.
    """
    segs = [[*seg] for seg in segments]
    if not segs or any(not seg for seg in segs):
        raise ValueError("join needs at least one non-empty segment")
    for i, seg in enumerate(segs):
        if any(b.t <= a.t for a, b in zip(seg, seg[1:])):
            raise ValueError(
                f"segment {i}: sample times not strictly increasing")
    for i, (a, b) in enumerate(zip(segs, segs[1:])):
        if not a[-1].t < b[0].t:
            raise ValueError(
                f"segments {i}/{i + 1} overlap or are out of order "
                f"({a[-1].t} then {b[0].t}); refusing to join")
    # Seed-boundary marking (see docstring): the last sample before
    # each later segment loses its accepted status, so the boundary
    # cannot join as continuous lock even when both sides accepted.
    for seg in segs[:-1]:
        if not seg[-1].lost:
            seg[-1] = dataclasses.replace(seg[-1], conf=0.0, lost=True,
                                          bridged=False, coasted=False)
    joined = [s for seg in segs for s in seg]
    if sample_times is None:
        result = joined
        return bridge_lost_spans(result, bridge_max_gap_s) \
            if bridge_max_gap_s is not None else result
    grid = [float(t) for t in sample_times]
    if any(b <= a for a, b in zip(grid, grid[1:])):
        raise ValueError("sample_times must be strictly increasing")
    if not grid:
        result = joined
        return bridge_lost_spans(result, bridge_max_gap_s) \
            if bridge_max_gap_s is not None else result
    first_t, last_t = joined[0].t, joined[-1].t
    out = []
    hold = None
    j = 0
    for t in grid:
        if t < first_t - 1e-9 or t > last_t + 1e-9:
            continue
        while j < len(joined) and joined[j].t < t - 1e-9:
            hold = joined[j]
            out.append(joined[j])
            j += 1
        if j < len(joined) and abs(joined[j].t - t) <= 1e-9:
            hold = joined[j]
            out.append(joined[j])
            j += 1
        elif hold is not None:
            out.append(TrackSample(t=t, yaw_deg=hold.yaw_deg,
                                   pitch_deg=hold.pitch_deg, conf=0.0,
                                   lost=True))
    out.extend(joined[j:])
    return bridge_lost_spans(out, bridge_max_gap_s) \
        if bridge_max_gap_s is not None else out


def track_subject_with_reseeds(provider, seeds, t_stamps, q_w,
                               sample_times, *, bridge_max_gap_s=None,
                               **track_kwargs):
    """Track from the first seed, manually re-seeding at each later seed.

    `seeds` is a non-empty, time-increasing sequence of `TrackSeed`:
    the first seed starts the track and every later seed is an
    explicit manual re-acquisition (in the GUI, a second drag-box) at
    its time -- the only way tracking resumes after a lost run. Each
    seed starts a fresh tracker segment (`track_subject` semantics,
    including its lost gates) over the stride grid times from its
    seed time up to the next seed time; segments are joined with
    `join_track_segments`, so stride times between a lost onset and
    the next seed stay explicit lost gap samples (hold-last yaw/pitch,
    lost=True) in the one returned v1 track, reported by `lost_spans`
    and by the `--subject-track` cert spans -- never presented as
    continuous lock. The last sample before each later seed is also
    marked lost by the join, so a re-seed issued while the previous
    segment is still locked (another subject, or a drift correction)
    is a visible boundary in `lost_spans`/cert/aim spans, not an
    unflagged locked-to-locked step. Without a later seed nothing
    re-acquires: a lost run stays lost to the end of the grid (the
    single-seed `track_subject` path is unchanged).

    `bridge_max_gap_s` (seconds; default None = no bridging) opts
    into `bridge_lost_spans` on the joined track -- see
    `join_track_segments`. Bridging asserts every later seed is the
    same subject (e.g. a seam re-acquisition); bridged spans are
    counted in `stats.n_bridged`/`stats.bridged_spans`, never in
    `n_lost`.

    `provider` requests stay non-decreasing in t across segments
    (each segment seeds at its seed time and tracks forward), as
    streaming providers require. Extra keyword arguments are the
    `track_subject` gates/crop parameters, applied to every segment.
    The returned stats pool the segment sample walls exactly
    (`sample_ms`); `seed_ms`/`seed_prefix_ms`/`wall_s` are segment
    sums and `prefix_s` is the first seed's media prefix.
    """
    seeds = list(seeds)
    if not seeds:
        raise ValueError("track_subject_with_reseeds needs at least one seed")
    if any(b.t <= a.t for a, b in zip(seeds, seeds[1:])):
        raise ValueError("seeds must be strictly increasing in t")
    times = [float(t) for t in sample_times]
    if not times or any(b <= a for a, b in zip(times, times[1:])):
        raise ValueError("sample_times must be strictly increasing")
    if seeds[0].t > times[0] + 1e-9:
        raise ValueError(
            f"first seed t={seeds[0].t} is after the first sample "
            f"time {times[0]}; no sample can precede the first seed")
    if seeds[-1].t > times[-1] + 1e-9:
        raise ValueError(
            f"last seed t={seeds[-1].t} is after the last sample "
            f"time {times[-1]}")
    results = []
    for i, seed in enumerate(seeds):
        next_t = seeds[i + 1].t if i + 1 < len(seeds) else None
        seg_times = [float(seed.t)] + [
            t for t in times
            if t > seed.t + 1e-9 and (next_t is None or t < next_t - 1e-9)]
        results.append(track_subject(
            provider, seed, t_stamps, q_w, seg_times, **track_kwargs))
    joined = join_track_segments([r.samples for r in results],
                                 sample_times=times,
                                 bridge_max_gap_s=bridge_max_gap_s)
    pooled = tuple(ms for r in results for ms in r.stats.sample_ms)
    stats = TrackStats(
        n_samples=len(joined),
        n_lost=sum(1 for s in joined if s.lost),
        seed_ms=float(sum(r.stats.seed_ms for r in results)),
        sample_ms_median=float(np.median(pooled)) if pooled else 0.0,
        sample_ms_p90=float(np.percentile(pooled, 90)) if pooled else 0.0,
        wall_s=float(sum(r.stats.wall_s for r in results)),
        span_s=float(joined[-1].t - joined[0].t) if len(joined) > 1 else 0.0,
        prefix_s=float(results[0].stats.prefix_s),
        seed_prefix_ms=float(sum(r.stats.seed_prefix_ms for r in results)),
        sample_ms=pooled,
        n_bridged=sum(1 for s in joined if s.bridged),
        bridged_spans=tuple(bridged_spans(joined)),
        n_coasted=sum(1 for s in joined if s.coasted),
        coasted_spans=tuple(coasted_spans(joined)))
    return TrackResult(samples=joined, stats=stats)
