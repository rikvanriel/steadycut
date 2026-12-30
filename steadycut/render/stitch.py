"""Two-pass blend stitch: the production stitch path.

Single-pass dfisheye draws the lens overlap twice with no blend (hard blue
core line, tone step, fringe 10-16 px on the T0 scoreboard). This module
stitches each lens to equirect separately -- with its own calibrated FOV,
per-clip gain match and per-body blue deflare -- and merges with a cached
ramp mask. Scoreboard (ski112): boundary step 22 -> 10 abs, fringe peak
35 -> 19, blue cast gone, remaining artifact a hairline achromatic cut.

Costs nothing when unused: every value here is generated on demand and
cached under ~/.cache/steadycut/stitch/, and the legacy single-pass path
stays available via StitchSpec(method="legacy").
"""
import json
import shlex
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from steadycut.render.sphere_maps import resolve_fov_pair

# Default per-lens FOVs fed to v360 when no per-body profile supplies a
# pair: the camera MODEL's nominal per-lens pair (LensGeometry in the
# model profile file, resolved in sphere_maps -- the single source for
# the fallback pair). These are nominal documents, not any body's fit:
# a body's fitted serving values -- its FOV pair, fitted B-lens roll
# and yaw deltas, rim onsets -- live in that body's registry optics
# profile (registry.record_fitted_optics) and are served generically
# by optics_select. Bodies without a fitted profile serve this nominal
# pair with roll/yaw/bias at their 0.0 (StitchSpec) defaults.
#
# The per-body fitted terms, when a profile carries them:
# - roll_b_deg: rotation about lens B's own optical axis nulling the
#   vertical seam step (dy dose zero crossing at both seams, dx
#   untouched), fitted per body by that dose-null procedure -- the
#   factory inter-lens quaternions do not encode it under any tested
#   frame map. 0.0 is the uncorrected path, bit-identical to no roll.
# - yaw_b_deg: rigid azimuth delta on lens B's v360 yaw=180 nulling the
#   common-mode horizontal seam step a FOV pair leaves (an FOV change
#   moves seams differentially, this residual moves them together).
#   Factory offset triplets do not corroborate it. 0.0 emits yaw=180
#   exactly, bit-identical to pre-yaw graphs.
# - seam_bias_deg: both seams move toward lens A's territory (seam512
#   +bias_px, seam1536 -bias_px at build width; delivered A incidence
#   at the seam 90->90-bias, B 90->90+bias), so neither ramp source
#   sits inside its rim fringe. DERIVED per body from measured
#   rim-fringe onsets in the body's optics profile
#   (rim_onset_a_deg/rim_onset_b_deg) by
#   sphere_maps.derive_seam_bias_deg -- no per-body value or serial
#   lives in code. Bodies without onsets, or with no clean window,
#   keep bias 0.0, the unbiased meridian/routed mask, bit-identical
#   to pre-bias masks.
LENS_FOV_A, LENS_FOV_B = resolve_fov_pair()
# Blend ramp matched to the measured overlap (~32 deg at serving FOV):
 # wide enough to dissolve the cut, narrow enough to starve the veil.
RAMP_DEG = 4.0
# Blue deflare polynomial, B excess vs normalized lens radius, fitted on
# smooth-snow B-G (+6 center -> +13 rim, both lenses, R-G flat). Subtracted
# from the blue channel pre-stitch. Ceiling x1.0: x1.6 shows over-subtraction
# banding + top plug by eye, so this is not a tuning knob.
DEFLARE_POLY = (5.39, -7.2, 9.36, -0.85)
# Rim-median gain default (lens B toward A, measured ski112). Per-clip
# re-measurement is the production rule (auto-exposure moves); these are the
# fallback when measurement fails, never silently carried as truth -- the
# caller records which was used in the certificate.
GAIN_DEFAULT = (1.016, 1.029, 1.043)  # B, G, R multipliers for lens B


def cache_dir() -> Path:
    d = Path.home() / ".cache" / "steadycut" / "stitch"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _bounded_name(name: str, limit: int = 255) -> str:
    """Cache filename bounded to NAME_MAX (255 bytes).

    A name that fits keeps its exact spelling, so existing cache hits
    are unchanged. A longer name keeps a readable prefix plus a
    truncated SHA-1 of the full name (extension preserved): the hash
    covers the whole key content, so keys differing only past the
    truncation point still get different files. Callers whose file
    has a longer-extension sibling (the rim carrier's .json sidecar)
    pass a smaller limit to reserve room for it.
    """
    import hashlib
    raw = name.encode()
    if len(raw) <= limit:
        return name
    stem, dot, ext = name.rpartition(".")
    suffix = f".{ext}" if dot and stem else ""
    base = stem if suffix else name
    marker = "_h" + hashlib.sha1(raw).hexdigest()[:16]
    budget = limit - len(suffix.encode()) - len(marker)
    head = base.encode()[:budget].decode("utf-8", "ignore")
    return f"{head}{marker}{suffix}"


def _roll_suffix(roll_b_deg: float) -> str:
    """v360 roll option spelling for lens B: "" at 0.0 (no term at all,
    so the default graph is bit-identical to the pre-roll graph),
    ":roll=<deg>" otherwise. Sign convention is ffmpeg's at yaw=180,
    measured by dot probe (see sphere_maps.lens_to_sphere)."""
    return f":roll={roll_b_deg:g}" if roll_b_deg else ""


def _roll_token(roll_b_deg: float) -> str:
    """Cache-key token for a nonzero roll; "" at 0.0 so every default
    key keeps its pre-roll spelling (existing cache hits survive)."""
    return f"_roll{roll_b_deg:g}" if roll_b_deg else ""


def _yaw_b_param(yaw_b_deg: float) -> float:
    """v360 yaw value for lens B: 180 + delta wrapped into [-180, 180]
    (ffmpeg rejects yaw outside that range, so a fitted positive
    dose emits a wrapped negative yaw). Delta 0.0 returns exactly 180.0, so the
    default graph spelling is unchanged. rorder is never set: ffmpeg's
    default ypr composition is required (see sphere_maps)."""
    if not yaw_b_deg:
        return 180.0
    return ((180.0 + float(yaw_b_deg) + 180.0) % 360.0) - 180.0


def _yaw_token(yaw_b_deg: float) -> str:
    """Cache-key token for a nonzero yaw delta; "" at 0.0 so every
    default key keeps its pre-yaw spelling (roll_token precedent)."""
    return f"_yaw{yaw_b_deg:g}" if yaw_b_deg else ""


def _seam_bias_token(seam_bias_deg: float) -> str:
    """Cache-key token for a nonzero seam bias; "" at 0.0 so every
    default key keeps its pre-bias spelling (yaw_token precedent).
    Unlike roll/yaw the mask CONTENT moves with the bias, so a stale
    mask reused under bias would serve the wrong seam silently."""
    return f"_seambias{seam_bias_deg:g}" if seam_bias_deg else ""


def _tone_field_name(stem: str, t: float, tag: str, nm: str,
                     seam_bias_deg: float) -> str:
    """Cache filename for one tone-lobe PNG.

    The lobe content moves with the seam bias (blend_weight at the
    biased meridian), and gains.json maps each bias-specific key
    to filenames: without the bias token a bias-B run overwrites
    bias-A's files under the same names, and a later bias-A cache
    hit hands back B's lobes. The conditional _seambias token
    (absent at bias 0, so default names keep their pre-bias
    spelling bit-identical) makes stale cross-reuse impossible.

    The _2seam token is UNconditional: the tone fit now spans both
    delivered seams for every spec (before, the second seam's lobe
    was identically zero), so lobe content near that seam changes
    at every bias including 0 -- a conditional token would serve
    stale one-seam lobes under the historical default names.
    tone_fields' gains.json key carries the matching _tone2seam
    segment so a pre-existing cache entry can never hit.

    The _elevgain2 token is likewise unconditional. The elevation
    stage runs on every fit and its B lobe carries the per-lens
    elevation gain whenever the overlap is measurable (every real
    scene), so B lobe content changes for every spec. It cannot
    follow the conditional-token precedent (_seambias/_roll/_yaw
    are functions of the spec, computable before any pixel is
    read): whether a correction was measured is pixel content, and
    a cache key that needs the frame read to decide its own name
    would defeat the cache it names. tone_fields' gains.json key
    carries the matching |toneelevgain2 segment. The token version
    bumped from _elevgain when the fit gained its output clip and
    upper brightness cap: lobes fitted without them (gain pulled
    toward 1.0 by saturated pairs, correction unclipped above 255)
    must never hit.
    """
    return (f"tone_{stem}_t{float(t):g}_{tag}_{nm}"
            f"{_seam_bias_token(seam_bias_deg)}_2seam_elevgain2.png")


def tone_fit_seam_label(seam_bias_deg: float) -> str:
    """Cert label for the seams the tone fit ran at.

    tone_fields fits with blend_weight at BOTH delivered seams
    (the meridians shifted by the seam bias, never the routed
    polylines), so the label names both: the derived dose at
    nonzero bias, plain meridians at 0. No hardcoded dose from an
    earlier draft.
    """
    bias = float(seam_bias_deg or 0.0)
    if bias:
        return f"both-meridians fit (d{bias:g} derived)"
    return "both-meridians fit (d0)"


@dataclass(frozen=True)
class StitchSpec:
    """How the sphere is assembled. method="blend" is production."""
    # "blend" is the default: the legacy single-pass seam (hard edge +
    # rim-blue line) is the wrong pixels to ship by accident. At
    # 960x720 out / 2048x1024 sphere the lens bake is 5.4 s / 8.5 s for
    # 3 s / 6 s windows; a full 6 s blend render is 16.3 s warm vs
    # 3.9 s legacy (~4x, on a loaded host), and 34.8 s (~9x) for a fresh
    # window that pays the per-window tone fit -- "warm" is the best
    # case, not the typical first window. A "~20 min per 6 s
    # window" figure predates the setpts/fps bake fix and is ~80x off
    # the measured wall. These numbers cover reframe.render only: the
    # CLI-level blend extras now default-on (select_optics grid fit at
    # 3 timestamps plus registry writes on known serials, sphere_still,
    # Viterbi seam routing, leveling, flow) are unmeasured and sit on
    # top. Explicit method="legacy" remains at measurement/preview call
    # sites that cannot see the seam and render many windows (sync scan,
    # pitch ladder, proxy, harness/calibration/framing instruments).
    method: str = "blend"
    lens_fov_a: float = LENS_FOV_A
    lens_fov_b: float = LENS_FOV_B
    roll_b_deg: float = 0.0  # fitted B clocking (deg, v360 roll sign at
    # yaw=180); 0.0 = no roll term anywhere, bit-identical to pre-roll.
    # The serving CLI sets it from the body's optics profile, if any.
    yaw_b_deg: float = 0.0  # fitted B yaw DELTA (deg added to v360
    # yaw=180, wrapped on emit); 0.0 = yaw=180 exactly, bit-identical
    # to pre-yaw graphs. Sold as a delta so default-0 identity is
    # auditable (roll_b_deg precedent). The serving CLI sets it from
    # the body's optics profile, if any.
    seam_bias_deg: float = 0.0  # derived seam-azimuth bias (deg toward
    # lens A's territory: seam512 +bias_px, seam1536 -bias_px at build
    # width); 0.0 = unbiased meridian/routed mask, bit-identical to
    # pre-bias masks. Applied as a polyline/meridian offset at every
    # routed-mask consumer (mask_path, stills, tone, leveling probe,
    # segment detection), never to the stored router polylines. The
    # serving CLI derives it per body from the optics profile's rim
    # onsets (sphere_maps.derive_seam_bias_deg); code carries no
    # per-body value. A bias outside the coverage-safe range for the
    # spec's FOV pair is refused loudly at mask build
    # (sphere_maps.check_seam_bias).
    lens_centers: tuple | None = None  # ((cx0,cy0),(cx1,cy1)) optical centers
    ramp_deg: float = RAMP_DEG
    deflare_poly: tuple = DEFLARE_POLY
    deflare_scale: tuple | None = None  # None = measure per clip (A, B);
    # the static poly fits one sun, per-lens scale fits this one
    gain: tuple | None = None  # None = measure per clip; else (B,G,R) + flag
    optics_id: str | None = None  # registry optics profile serving this render
    fov_source: str | None = None  # stored-fitted|stored|fresh|
    # model-fallback|spec (spec = explicit spec pair, cert fallback
    # only): where lens_fov_a/b came from; recorded in the certs,
    # pixel-irrelevant given the pair itself (absent from cache keys)
    superseded_optics: tuple = ()  # every other stored registry id
    # beside the served fitted profile (empty on every other path);
    # cert-only like fov_source, absent from cache keys on purpose
    leveling: tuple | None = None  # (pos_frame, neg_frame) seam softener or None
    seam: str = "meridian"  # or "routed": Viterbi polyline mask
    seam_path: str | None = None  # npz {seam_x: polyline} when seam=routed
    rim_trim_bin: int | None = 92  # serving mask: a lens contributes only
    # inside this rim-profile bin's upper edge (apply_rim_trim); None = off
    trim_certs: bool = True  # serving mask carries per-segment (<=4 s)
    # auto_repair cert trim rects (segment_trim_masks); stills path untouched


def rim_cap_deg(fov_deg: float, bin_index: int = 92) -> float:
    """Incidence in degrees at a rim-profile bin's upper edge.

    The rim profile (rim.py) bins normalized lens radius into 96 bins
    spanning 0..1.02, so bin k's upper edge is (k+1)*1.02/96 of the
    half-width (the pixel radius C). The projection is equidistant
    (r = f*theta with f = C/(half-FOV)), so that radius fraction times
    the half-FOV is the incidence angle. Per bin that is 1.02/96 of
    the half-FOV: 0.978 deg/bin at 184 deg (bin 92 -> 90.91 deg) and
    0.991 deg/bin at 186.5 deg (bin 92 -> 92.14 deg).
    """
    return (bin_index + 1) * (1.02 / 96) * (fov_deg / 2)


def _delivered_incidence(w: int, h: int):
    """Per-pixel incidence from each lens axis in the delivered frame.

    Delivered (v360 output) frame geometry, matching
    nearfield.lens_validity: lens A axis at x=w/2, lens B axis at x=0.
    Returns (inc_a, inc_b) in radians.
    """
    import numpy as np
    ys, xs = np.mgrid[0:h, 0:w].astype(float)
    az = (xs / w) * 2 * np.pi
    el = (0.5 - ys / h) * np.pi
    dz = np.cos(el) * np.cos(az)
    return (np.arccos(np.clip(-dz, -1, 1)),
            np.arccos(np.clip(dz, -1, 1)))


def apply_rim_trim(wgt, fov_a: float, fov_b: float, bin_index: int = 92):
    """Force single-source where a lens is past its rim cap.

    wgt is the serving B-selection weight (1 = B shown, 0 = A shown;
    see mask_path). A lens contributes only inside the incidence cap
    of rim_cap_deg for its own FOV: where only B is inside its cap
    wgt = 1, where only A is, wgt = 0; where both are inside (the
    seam core) the routed/blend weight stands. The caps sum past
    180 deg at serving FOVs and the two axes are antipodal, so at
    least one lens is always inside its cap -- no hole is created.
    Measured effect at serving FOVs/bin 92 is at the ramp edges
    only: in rows 0-100 of the 2048x1024 sphere the rim-trimmed and
    plain masks differ in 0 pixels (max delta <=0.24 in weight), so
    this trim does not reach the near-pole rows and cannot be
    credited or blamed for polar-band artefacts there.
    """
    import numpy as np
    h, w = np.asarray(wgt).shape[:2]
    inc_a, inc_b = _delivered_incidence(w, h)
    cap_a = np.radians(rim_cap_deg(fov_a, bin_index))
    cap_b = np.radians(rim_cap_deg(fov_b, bin_index))
    out = np.array(wgt, dtype=float)
    out = np.where((inc_b <= cap_b) & (inc_a > cap_a), 1.0, out)
    out = np.where((inc_a <= cap_a) & (inc_b > cap_b), 0.0, out)
    return out


def apply_serving_trim(wgt, rects, valid_a, valid_b):
    """Cert trim rects on a serving weight, validity-restored in-rect.

    Same semantics as the stills repair merge (repair_spans):
    apply_trim zeroes the B-selection weight over each rect (A
    sole-source), then pixels the other lens cannot cover are
    restored -- where A is invalid B shows, where B is invalid A
    shows. The restore is confined to the rects (expanded by the
    trim feather) so the routed weight elsewhere is untouched.
    valid_a/valid_b are the segment's eroded colour validity, the
    same validity the stills merge uses. Serving passes ONE validity
    snapshot per segment -- the first successful probe's pair, used
    for the whole <=4 s segment (trim-only U1: no per-frame warp or
    patch). The stills repair_spans recomputes validity at its own
    instant, so a still's validity edge tracks the instant while the
    serving edge is segment-old; measured on the corridor window the
    serving validity-edge jump reads larger than the still's
    (133 vs 87 DN median in that comparison).
    """
    import numpy as np
    from steadycut.render.dup_trim import FEATHER, apply_trim
    w = apply_trim(np.asarray(wgt, dtype=float), list(rects))
    h, width = w.shape[:2]
    zone = np.zeros((h, width), bool)
    grow = 2 * FEATHER
    for (y0, y1, x0, x1) in rects:
        zone[max(0, y0 - grow):min(h, y1 + grow),
             max(0, x0 - grow):min(width, x1 + grow)] = True
    w = np.where(zone & ~np.asarray(valid_a, bool), 1.0, w)
    w = np.where(zone & ~np.asarray(valid_b, bool), 0.0, w)
    return w


MASK_CACHE_MAX_FILES = 64  # bound on cached serving masks (PNG + segment
# tracks) kept in cache_dir(); oldest by mtime pruned on each new write.
# The validity hash stays in the PNG key (same rects + different validity
# must not share a file), so the bound, not key-dropping, caps growth.


def _prune_mask_cache(directory=None, keep=None):
    """Drop oldest cached serving masks past MASK_CACHE_MAX_FILES.

    Only files this path owns (mask_*.png, maskseg_*.mkv) are counted
    or removed; other cache entries (deflare/rim carriers) stand.
    """
    d = Path(directory) if directory is not None else cache_dir()
    limit = MASK_CACHE_MAX_FILES if keep is None else keep
    files = [p for p in d.glob("mask_*.png")]
    files += list(d.glob("maskseg_*.mkv"))
    if len(files) <= limit:
        return
    files.sort(key=lambda p: (p.stat().st_mtime, p.name))
    for p in files[:len(files) - limit]:
        try:
            p.unlink()
        except OSError:
            pass


def mask_path(lens_fov_a: float, ramp_deg: float,
              w: int = 2048, h: int = 1024, fov_b: float | None = None,
              polylines: dict | None = None,
              rim_trim_bin: int | None = 92, trim_rects=(),
              trim_validity=None, roll_b_deg: float = 0.0,
              yaw_b_deg: float = 0.0,
              seam_bias_deg: float = 0.0) -> Path:
    """Cached blend ramp mask: 255 at sphere front, 0 at sphere back.

    Generated analytically from sphere yaw (sphere_maps.blend_weight), NOT
    with the old geq radial ramp, which wandered ~220 px off-meridian by row
    256. Same polarity as the retired bytes and the same serving graph; new
    cache key (v2).

    Polarity, carefully: in sphere_filtergraph the B track carries yaw=180,
    so B's lens center sits at x=0 and A's at x=1024; maskedmerge white
    selects the SECOND input. The PNG is therefore 255 where the graph shows
    B (front) and 0 where it shows A — proven by the delivered blend renders
    and by the 7.2-vs-76.5 inverted-merge probe, not by the filter docs.

    Shared serving preparation (the stills path builds its own weight
    and is untouched): rim_trim_bin forces single-source past the rim
    cap (apply_rim_trim) and trim_rects carry auto_repair cert spans
    at segment cadence (apply_serving_trim, gated rects only --
    skipped spans never trim). Both are in the cache key: a plain
    routed mask, a rim-trimmed mask, and a cert-trimmed mask are
    three different files. trim_validity is the (validA, validB)
    eroded-validity pair the rect restore reads; without it the
    analytic model validity stands in. The validity hash stays in
    the key (correctness above); mask files are bounded by
    MASK_CACHE_MAX_FILES with oldest-mtime pruning on new writes.
    roll_b_deg rides the key only when nonzero (mask content is
    roll-invariant -- rotation about B's axis leaves incidence and
    validity unchanged -- but the serving spec identity differs).
    yaw_b_deg likewise rides the key only when nonzero (mask content
    is the sphere-frame ramp: seam meridians and sphere yaw do not
    move with B content, so the ramp itself is yaw-invariant -- but
    the serving spec identity differs).
    seam_bias_deg moves the ramp content itself (polylines offset
    before hashing, meridians shifted in blend_weight), so it rides
    the key whenever nonzero and an out-of-coverage bias is refused
    before any cache lookup: a stale unbiased mask under bias would
    serve the wrong seam silently. Rim/rect prep applies on top of
    the biased ramp, so trims follow the biased seam by construction.
    """
    from steadycut.render.sphere_maps import (MASK_VERSION, blend_weight,
                                              check_seam_bias)
    import numpy as np
    fb0 = fov_b if fov_b is not None else LENS_FOV_B
    check_seam_bias(lens_fov_a, fb0, ramp_deg, seam_bias_deg)
    fb = fb0
    tag = ""
    if polylines is not None:
        from steadycut.render.sphere_maps import (offset_polylines,
                                                  routed_weight)
        import hashlib
        # Hash the BIASED polylines routed_weight will build from, so
        # the tag names the content actually written (raw polys +
        # bias would alias a different raw set at bias 0).
        hashed = offset_polylines(polylines, seam_bias_deg, w)
        key = hashlib.sha1(np.concatenate(
            [np.asarray(v, dtype=np.float32).ravel()
             for _, v in sorted(hashed.items())]).tobytes()).hexdigest()[:12]
        tag = f"_r{key}"
    prep_tag = ""
    rects = [tuple(int(v) for v in r) for r in trim_rects]
    if rim_trim_bin is not None:
        prep_tag += f"_rim{int(rim_trim_bin)}"
    if rects:
        import hashlib
        import json as _json
        rh = hashlib.sha1(_json.dumps(rects).encode()).hexdigest()[:12]
        prep_tag += f"_trim{rh}"
        if trim_validity is not None:
            vh = hashlib.sha1(
                np.asarray(trim_validity[0], bool).tobytes()
                + np.asarray(trim_validity[1], bool).tobytes()
            ).hexdigest()[:8]
            prep_tag += f"v{vh}"
    dst = (cache_dir() /
           _bounded_name(f"mask_{MASK_VERSION}_F{lens_fov_a:g}-{fb:g}"
                         f"_R{ramp_deg:g}_{w}x{h}{tag}{prep_tag}"
                         f"{_roll_token(roll_b_deg)}"
                         f"{_yaw_token(yaw_b_deg)}"
                         f"{_seam_bias_token(seam_bias_deg)}.png"))
    if dst.exists():
        try:
            dst.touch()
        except OSError:
            pass
        return dst
    if polylines is None:
        wgt, _ = blend_weight(w, h, ramp_deg, lens_fov_a, fb,
                              seam_bias_deg=seam_bias_deg)
    else:
        wgt, _ = routed_weight(w, h, ramp_deg, lens_fov_a, fb,
                               polylines=polylines,
                               seam_bias_deg=seam_bias_deg)
    if rim_trim_bin is not None:
        wgt = apply_rim_trim(wgt, lens_fov_a, fb, int(rim_trim_bin))
    if rects:
        if trim_validity is None:
            from steadycut.render.nearfield import lens_validity
            trim_validity = lens_validity(h, w, lens_fov_a, fb)
        wgt = apply_serving_trim(wgt, rects, trim_validity[0],
                                 trim_validity[1])
    cv2 = __import__("cv2")
    cv2.imwrite(str(dst), (wgt * 255).astype(np.uint8))
    _prune_mask_cache()
    return dst


def deflare_frame(lens_fov: float, poly: tuple, scale=1.0,
                  size: int = 2880, center: float = 1440.0) -> Path:
    """Cached blue-excess field for one lens: blend-subtracted fast.

    geq per frame costs ~1 fps; a static correction frame subtracted with the
    SIMD blend filter costs nothing per frame. Generated with numpy (exact
    polynomial, no geq parsing risk), cached per body curve. scale is the
    per-clip flare (measure_deflare_scale): float, or a 10-list of
    per-radial-bin scales (this sun's shape, not just its magnitude).
    Cached per curve+scale.
    """
    import numpy as np
    key = _deflare_key(poly, scale)
    dst = cache_dir() / _bounded_name(f"deflare_{key}_{size}.png")
    if dst.exists():
        return dst
    excess = _deflare_excess(poly, scale, size, center)
    cv2 = __import__("cv2")
    img = np.zeros((size, size, 3), np.uint8)
    img[:, :, 0] = np.clip(excess, 0, 255).astype(np.uint8)
    cv2.imwrite(str(dst), img)
    return dst


def _deflare_key(poly: tuple, scale) -> str:
    import json as _json
    return ("_".join(f"{c:g}" for c in poly) + "_x" +
            (_json.dumps(scale) if isinstance(scale, list)
             else f"{float(scale):.3f}"))


def _deflare_excess(poly: tuple, scale, size: int, center: float):
    import numpy as np
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    r = np.hypot(xx - center, yy - center) / center
    base = np.polyval(np.array(poly), np.clip(r, 0, 1.05))
    if isinstance(scale, list):
        s = np.interp(np.clip(r, 0, 1.0) * 10 - 0.5, np.arange(10),
                      np.asarray(scale, float))
        return base * np.clip(s, 0, 2.5)
    return float(scale) * base


# Rim-blue fold: the video bake subtracts a looped deflare carrier per
# lens; the stills path additionally applies rim_blue_correct (radial
# B-excess above mid-field baseline) per frame. Folding the measured
# rim subtract field into that carrier gives the bake the stills rim
# stage at zero per-frame cost and no graph change. The conversion
# below mirrors rim_blue_correct exactly (same baseline band, same
# clip, same radial blur kernel, same radial interp); test_seam_parity
# pins the folded field against rim_blue_correct itself so the two
# cannot drift silently. rim.py is untouched by this change.
RIM_FOLD_MAX = 254  # carrier saturation ceiling (below uint8 max)


def _rim_corr_raw(centers, prof):
    """Unblurred rim correction for one profile, NaN where unmeasured.

    Mirrors rim_blue_correct: baseline is the median profile over
    centers 0.45..0.7, bins below baseline clip to 0. Returns None
    when fewer than 8 bins were measured (rim_blue_correct's guard).
    """
    import numpy as np
    centers = np.asarray(centers, float)
    prof = np.asarray(prof, float)
    ok = ~np.isnan(prof)
    if ok.sum() < 8:
        return None
    band = ok & (centers > 0.45) & (centers < 0.7)
    if band.sum() == 0:
        return None
    base = float(np.median(prof[band]))
    corr = np.clip(prof - base, 0, None)
    corr[~ok] = np.nan
    return corr


def _rim_blur(corr):
    import numpy as np
    cv2 = __import__("cv2")
    filled = np.where(np.isnan(corr), 0.0, corr)
    return cv2.GaussianBlur(filled.reshape(-1, 1), (1, 3), 0)[:, 0]


def rim_subtract_corr(centers, prof):
    """Blurred rim correction for ONE profile (rim_blue_correct's field).

    Zeros when the profile is unusable, matching rim_blue_correct's
    early return.
    """
    import numpy as np
    raw = _rim_corr_raw(centers, prof)
    if raw is None:
        return np.zeros(len(np.asarray(centers)), float)
    return _rim_blur(raw)


def median_rim_corr(centers, profiles):
    """Median rim correction over sampled profiles (per lens).

    Per-sample raw corrections are median-combined bin by bin
    (NaN-aware: a bin unmeasured in one sample does not vote), then
    blurred once with rim_blue_correct's kernel. A single profile
    reduces exactly to rim_subtract_corr.
    """
    import numpy as np
    centers = np.asarray(centers, float)
    raws = [c for c in (_rim_corr_raw(centers, p) for p in profiles)
            if c is not None]
    if not raws:
        return np.zeros(len(centers), float)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        med = np.nanmedian(np.stack(raws), axis=0)
    return _rim_blur(med)


def rim_field(shape, centers, corr):
    """Radial rim subtract field over a lens frame (h, w).

    Same geometry as rim_blue_correct: radius normalized by w/2 about
    (w/2, h/2), correction interpolated over profile centers.
    """
    import numpy as np
    h, w = shape[:2]
    ys, xs = np.mgrid[0:h, 0:w]
    r = np.sqrt((xs - w / 2) ** 2 + (ys - h / 2) ** 2) / (w / 2)
    return np.interp(r.flat, np.asarray(centers, float),
                     np.asarray(corr, float)).reshape(h, w)


def fold_deflare_rim(deflare_excess, rim_sub):
    """Carrier B plane = deflare + rim, clipped at RIM_FOLD_MAX.

    Returns (uint8 plane, n_clipped) where n_clipped counts pixels
    whose summed excess exceeded the ceiling; clipping there
    (never wraparound) keeps a saturated carrier a slightly weaker
    subtract instead of a blue add.
    """
    import numpy as np
    total = (np.clip(np.asarray(deflare_excess, float), 0, None)
             + np.clip(np.asarray(rim_sub, float), 0, None))
    n_clipped = int((total > RIM_FOLD_MAX).sum())
    plane = np.clip(total, 0, RIM_FOLD_MAX).astype(np.uint8)
    return plane, n_clipped


def _rim_hash(corr, centers) -> str:
    import hashlib
    import numpy as np
    blob = (np.asarray(corr, np.float64).tobytes()
            + np.asarray(centers, np.float64).tobytes())
    return hashlib.sha1(blob).hexdigest()[:12]


def deflare_rim_frame(lens_fov: float, poly: tuple, scale, rim_corr,
                      rim_centers, size: int = 2880,
                      center: float = 1440.0):
    """Cached deflare carrier with the rim subtract field folded in.

    B channel = deflare excess + rim field, the exact pixel field the
    bake blend already subtracts. Cache key APPENDS a hash of the rim
    correction to the plain deflare key, so a pre-fold carrier (or one
    measured for a different window) can never be reused here.
    lens_fov is accepted for call-site symmetry with deflare_frame;
    the radial fields do not depend on it. Returns (path, info) with
    info["clipped"] the saturated-pixel count (0 in practice; printed
    by the caller when nonzero). The count is persisted in a sidecar
    next to the carrier PNG so a cache hit reports the same count;
    a missing sidecar (carrier cached before sidecars existed)
    reports 0.
    """
    import numpy as np
    key = _deflare_key(poly, scale)
    rhash = _rim_hash(rim_corr, rim_centers)
    # Bound to 254, not 255: the .json sidecar below is one byte
    # longer than the .png and must fit the same component limit.
    dst = cache_dir() / _bounded_name(
        f"deflare_{key}_rim{rhash}_{size}.png", limit=254)
    sidecar = dst.with_suffix(".json")
    if dst.exists():
        try:
            clipped = int(json.loads(sidecar.read_text())["clipped"])
        except (OSError, ValueError, KeyError, TypeError):
            clipped = 0
        return dst, {"clipped": clipped, "cached": True,
                     "rim_hash": rhash}
    excess = _deflare_excess(poly, scale, size, center)
    # rim_field centers on (size/2, size/2); center defaults to size/2
    # for square carriers, matching rim_blue_correct's geometry.
    field = rim_field((size, size), rim_centers, rim_corr)
    plane, n_clipped = fold_deflare_rim(excess, field)
    cv2 = __import__("cv2")
    img = np.zeros((size, size, 3), np.uint8)
    img[:, :, 0] = plane
    cv2.imwrite(str(dst), img)
    sidecar.write_text(json.dumps({"clipped": n_clipped}))
    return dst, {"clipped": n_clipped, "rim_hash": rhash,
                 "rim_max": float(np.max(field)) if field.size else 0.0}


def rim_sample_times(start, duration, n: int = 5):
    """Equispaced measurement instants across a render window.

    Window start inclusive, last sample at (n-1)/n of the window (an
    extract exactly at window end can miss EOF). Without a duration
    only the window start is sampled.
    """
    start0 = 5.0 if start is None else float(start)
    if duration is None or float(duration) <= 0:
        return [start0]
    return [start0 + float(duration) * i / n for i in range(n)]


def measure_rim_corr(source: str, spec, gain: tuple, scl,
                     start, duration):
    """Per-lens median rim correction over sampled window frames.

    Measured the stills way (lens_equirects order): lens A with its
    deflare subtracted, lens B gain-multiplied then deflare-
    subtracted, rim_profile on each processed frame, median radial
    correction per lens over the sampled instants (rim_sample_times).
    Extract failures skip that instant but never vanish: usable
    frames short of the sampled instants print a CLI| WARNING naming
    lens and counts, and a lens with no usable frame raises (parity
    with lens_equirects) instead of baking a zero fold under a fresh
    _rim key. Returns (centers, corr_a, corr_b, info).
    """
    import numpy as np
    from steadycut.render.rim import rim_profile
    centers = 0.5 * (np.linspace(0, 1.02, 97)[:-1]
                     + np.linspace(0, 1.02, 97)[1:])
    times = rim_sample_times(start, duration)
    profs = {"A": [], "B": []}
    if not isinstance(scl, (tuple, list)):
        scl = (float(scl), float(scl))
    gain_arr = np.array(gain, np.float32)
    planes = {}
    cv2 = __import__("cv2")
    for tag, fov, s in (("A", spec.lens_fov_a, scl[0]),
                        ("B", spec.lens_fov_b, scl[1])):
        p = deflare_frame(fov, spec.deflare_poly, s)
        planes[tag] = cv2.imread(str(p))[:, :, 0].astype(np.float32)
    with tempfile.TemporaryDirectory() as tmp:
        for t in times:
            frames = {}
            for trk, tag in ((0, "A"), (1, "B")):
                out = f"{tmp}/{tag}_{t:.3f}.png"
                try:
                    subprocess.run(
                        f"ffmpeg -hide_banner -v error -ss {t} "
                        f"-i {shlex.quote(source)} -map 0:v:{trk} "
                        f"-frames:v 1 -y {out}", shell=True, check=True,
                        timeout=120)
                    frames[tag] = cv2.imread(out)
                except Exception:
                    frames[tag] = None
            if frames["A"] is None or frames["B"] is None:
                continue
            for tag in ("A", "B"):
                img = frames[tag].astype(np.float32)
                plane = planes[tag]
                if plane.shape[:2] != img.shape[:2]:
                    plane = cv2.resize(plane, (img.shape[1],
                                               img.shape[0]))
                if tag == "B":
                    img = np.clip(img * gain_arr, 0, 255)
                img[:, :, 0] = np.clip(img[:, :, 0] - plane, 0, 255)
                _, prof = rim_profile(img.astype(np.uint8))
                profs[tag].append(prof)
    unusable = []
    for tag in ("A", "B"):
        n = len(profs[tag])
        if n < len(times):
            print(f"CLI| WARNING rim measure lens {tag}: usable "
                  f"frames {n}/{len(times)} sampled instants")
        if n == 0:
            unusable.append(tag)
    if unusable:
        raise RuntimeError(
            f"rim measure: no usable frames for lens "
            f"{'/'.join(unusable)} (0/{len(times)} sampled instants "
            f"for {source}); refusing to bake a zero rim fold")
    corr_a = median_rim_corr(centers, profs["A"])
    corr_b = median_rim_corr(centers, profs["B"])
    info = {"times": times, "n": [len(profs["A"]), len(profs["B"])],
            "max": [float(corr_a.max()), float(corr_b.max())]}
    return centers, corr_a, corr_b, info


def measure_deflare_scale(source: str, poly: tuple, t: float = 5.0):
    """Per-lens flare magnitude (A, B) for the static deflare poly.

    The two lenses flare differently (Jan26: A a +3 white rim ring, B +22
    blue sky flare) — a shared scale fixes the average and overshoots the
    cleaner lens. Ratios measured blue-excess against the poly prediction
    per radial bin, median per lens. 1.0 when a lens shows nothing to
    scale. Clamped 0..2.5. Cached per file+t. Returns (scale_A, scale_B).

    Extracts both lens frames at the render time, takes flat bright pixels
    (sky/snow: bright + neutral, mid-field disk so scene gradients don't
    pose as flare), and ratios measured blue-excess (B minus neutral
    baseline R) against the poly prediction per radial bin. Median per
    lens over bins with real predicted flare; 1.0 when nothing is
    predicted and little is seen (no flare to scale). Clamped 0..2.5:
    a blind scale-up paints blue where the model has no support.
    """
    import numpy as np
    key_src = (f"{Path(source).resolve()}|{Path(source).stat().st_size}"
               f"|{round(t, 1)}|deflare4")
    cache = cache_dir() / "gains.json"
    try:
        db = json.loads(cache.read_text()) if cache.exists() else {}
        if key_src in db:
            v = db[key_src]
            return tuple(v) if isinstance(v, list) else (1.0, 1.0)
    except (OSError, ValueError):
        db = {}
    scale = (1.0, 1.0)
    try:
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            for trk, tag in ((0, "A"), (1, "B")):
                subprocess.run(
                    f"ffmpeg -hide_banner -v error -ss {t} -i {source} "
                    f"-map 0:v:{trk} -frames:v 1 -y {tmp}/{tag}.png",
                    shell=True, check=True, timeout=120)
            cv2 = __import__("cv2")
            pred = np.polyval(np.array(poly, float),
                              np.clip(np.linspace(0, 1.0, 10), 0, 1.05))
            scales = []
            for tag in ("A", "B"):
                img = cv2.imread(f"{tmp}/{tag}.png").astype(np.float32)
                yy, xx = np.mgrid[0:2880, 0:2880]
                r = np.hypot(xx - 1440, yy - 1440) / 1440
                g = img.mean(axis=2)
                # rim-inclusive (r<1.0): the seam lives at the rim, and a
                # mid-field-only fit need not hold there (Jan26 snow-blue
                # at 1536 survived a mid-field scale). Bright gate drops
                # the black exterior; neutral gate drops trees/texture.
                flat = (r < 1.0) & (g > 150) & (
                    np.abs(img[:, :, 1] - img[:, :, 2]) < 15)
                # per-BIN scale (shape, not just magnitude): the static
                # poly's shape is one sun's; this sun differs by radius.
                # Rim bins first (the seam lives at r~0.94); fall back
                # inward only when the rim is empty. Smoothed over radius
                # (noisy bins must not whip the correction).
                bin_s = np.full(10, np.nan)
                if flat.mean() >= 0.05:
                    exc = img[:, :, 0] - img[:, :, 2]
                    for rmin in (0.8, 0.0):
                        for i in range(10):
                            if i / 10 < rmin or not np.isnan(bin_s[i]):
                                continue
                            m = flat & (r >= i / 10) & (r < (i + 1) / 10)
                            if m.sum() < 2000 or pred[i] < 3.0:
                                continue
                            got = float(np.median(exc[m]))
                            if got > 1.0:
                                bin_s[i] = min(max(got / pred[i], 0.0),
                                               2.5)
                        if not np.isnan(bin_s[8:]).all():
                            break
                if np.isnan(bin_s).all():
                    scales.append(1.0)
                    continue
                # fill gaps from neighbors, smooth, fall back to 1.0 where
                # the model has no support
                xs10 = np.arange(10)
                ok = ~np.isnan(bin_s)
                filled = np.interp(xs10, xs10[ok], bin_s[ok],
                                   left=bin_s[ok][0], right=bin_s[ok][-1])
                sm = np.convolve(filled, [0.25, 0.5, 0.25], mode="same")
                scales.append(sm.tolist())
            scale = (scales[0], scales[1])
            db[key_src] = list(scale)
            cache.write_text(json.dumps(db))
    except Exception:
        pass
    return scale if isinstance(scale, tuple) else (1.0, 1.0)


def measure_gain(source: str, t: float = 5.0) -> tuple:
    """Per-clip gain (lens B toward A), cached per file+time.

    Snow-first: median over neutral-bright mid-field pixels (the same
    illuminant as the seam content), i.e. overlap-mean gain matching in
    the Brown & Lowe sense (see docs/sources.md). Rim-annulus fallback when no snow:
    rim gain measured on edges hurts snow, and AE drifts across a clip,
    so the cache key carries the measurement time and callers pass the
    render time, not a fixed 5 s. Neutral scalar for snow (hue matches);
    per-channel rim legacy below. Falls back to GAIN_DEFAULT on failure.

    Auto-exposure moves per clip, so this is measured, not stored: one
    frame per track at the render time. The caller records which in the
    certificate.
    """
    import numpy as np
    key_src = (f"{Path(source).resolve()}|{Path(source).stat().st_size}"
               f"|{round(t, 1)}")
    cache = cache_dir() / "gains.json"
    try:
        db = json.loads(cache.read_text()) if cache.exists() else {}
        if key_src in db:
            return tuple(db[key_src])
    except (OSError, ValueError):
        db = {}
    cv2 = __import__("cv2")
    gains = GAIN_DEFAULT
    try:
        with tempfile.TemporaryDirectory() as tmp:
            for trk, tag in ((0, "A"), (1, "B")):
                subprocess.run(
                    f"ffmpeg -hide_banner -v error -ss {t} -i {source} "
                    f"-map 0:v:{trk} -frames:v 1 -y {tmp}/{tag}.png",
                    shell=True, check=True, timeout=120)
            yy, xx = np.mgrid[0:2880, 0:2880]
            r = np.hypot(xx - 1440, yy - 1440)
            imgs = {tag: cv2.imread(f"{tmp}/{tag}.png").astype(np.float32)
                    for tag in ("A", "B")}
            # Snow first (mid-field, same illuminant as the seam content):
            # rim-annulus gain measured on edges actively hurts snow (Jan26:
            # rim 1.005 match, snow B/A 1.02 — the rim boost doubled the
            # snow step). Neutral scalar: snow hue already matches (B-R
            # within 2); per-channel risks the Feb21 green tint.
            snow = {}
            for tag, img in imgs.items():
                g = img.mean(axis=2)
                m = ((r < 1200) & (g > 150)
                     & (np.abs(img[:, :, 0] - img[:, :, 2]) < 20)
                     & (np.abs(img[:, :, 1] - img[:, :, 2]) < 20))
                snow[tag] = (m.mean(), np.median(img[m].reshape(-1, 3),
                                                 axis=0) if m.any() else None)
            if (snow["A"][1] is not None and snow["B"][1] is not None
                    and snow["A"][0] > 0.10 and snow["B"][0] > 0.10):
                g = float(snow["A"][1].mean() / snow["B"][1].mean())
                g = min(max(g, 0.9), 1.1)
                gains = (g, g, g)
            else:
                m = (r >= 1350) & (r < 1440)
                meds = []
                for tag in ("A", "B"):
                    meds.append(np.median(imgs[tag][m].reshape(-1, 3),
                                          axis=0))
                a, b = meds
                gains = tuple(float(x) for x in a / np.maximum(b, 1))
                gains = tuple(min(max(g, 0.9), 1.1) for g in gains)  # sanity
            db[key_src] = list(gains)
            cache.write_text(json.dumps(db))
    except Exception:
        pass
    return gains


def bake_lens_tracks(source: str, spec: StitchSpec, gain: tuple,
                     start: float | None, duration: float | None,
                     workdir: Path, fps: str = "30000/1001") -> tuple[Path, Path]:
    """Bake deflared + gain-matched lens tracks to temp mp4s (one pass).

    Does the expensive per-lens work (blue-deflare subtract, gain match)
    OUTSIDE the sphere graph; see sphere_filtergraph for why that matters.
    Two outputs from one decode via split, so the source is read once.
    """
    scl = spec.deflare_scale
    if scl is None:
        scl = measure_deflare_scale(source, spec.deflare_poly,
                                    start if start is not None else 5.0)
    if not isinstance(scl, (tuple, list)):
        scl = (float(scl), float(scl))
    # Rim fold: measure the stills rim correction per lens over this
    # window and fold it into the deflare carriers below. The graph
    # is unchanged -- the same looped carriers are blend-subtracted
    # at the same point, now carrying deflare+rim.
    centers, corr_a, corr_b, rinfo = measure_rim_corr(
        source, spec, gain, scl, start, duration)
    dbA, finfo_a = deflare_rim_frame(spec.lens_fov_a, spec.deflare_poly,
                                    scl[0], corr_a, centers)
    dbB, finfo_b = deflare_rim_frame(spec.lens_fov_b, spec.deflare_poly,
                                    scl[1], corr_b, centers)
    print(f"CLI| rim fold A n={rinfo['n'][0]} max={rinfo['max'][0]:.1f} "
          f"B n={rinfo['n'][1]} max={rinfo['max'][1]:.1f} "
          f"clipped={finfo_a['clipped'] + finfo_b['clipped']}")
    gb, gg, gr = gain
    a_out, b_out = workdir / "lensA.mp4", workdir / "lensB.mp4"

    # Frame cap, not -t: an input-side -t was observed to be ignored (5568
    # frames for a 3 s window), so bound each output by frame count instead.
    import math
    nframes = None
    if duration is not None:
        try:
            from steadycut.render.reframe import source_fps as _fps
            nframes = math.ceil(duration * (_fps(source) or 29.97)) + 5
        except Exception:
            nframes = None
    # [1:v]/[2:v] are the per-lens deflare frames (different flare per
    # lens: a shared frame fixes the average and overshoots the cleaner
    # one). A filter output feeds exactly ONE link, so no split needed.
    # setpts rebase is REQUIRED, not cosmetic: -ss as an input option leaves
    # the original timestamps (~110 s) on the baked frames, while the ramp
    # mask (looped still) and the sendcmd file both live at 0. The framesync
    # inside maskedmerge then starves (a 3 s window burned 200+ CPU-min with
    # zero bytes out). PTS-STARTPTS puts every input on the same clock.
    lv = ""
    if spec.leveling is not None:
        # Seam softener on track B (deflare precedent for asymmetric): add
        # the positive lobe, subtract the negative, around the gain stage.
        # ALL blend inputs stay gbrp (the old deflare path's convention);
        # a single format=yuv444p closes the chain. Converting mid-chain
        # (format= inside a blend) feeds the next blend mismatched planes
        # and the output comes out monochrome green — measured, v3.
        lv = ("[b0][lvP]blend=all_mode=addition[bx];"
              "[bx][lvN]blend=all_mode=subtract[by];")
    fc = (
        f"[0:v:0]format=gbrp[a0];[1:v]format=gbrp[df1];[2:v]format=gbrp[df2];"
        + (f"[3:v]format=gbrp[lvP];[4:v]format=gbrp[lvN];"
           if spec.leveling is not None else "") +
        # fps AFTER setpts (CFR rebase): the two .insv streams have
        # independent clocks (PTS gaps in B); without this the downstream
        # maskedmerge framesync starves intermittently and the B half of
        # the delivered frame blinks black (measured 19.8 DN every few
        # frames). Filling by duplication, never by black.
        f"[a0][df1]blend=all_mode=subtract,format=yuv444p,"
        f"setpts=PTS-STARTPTS,fps={fps}[a];"
        f"[0:v:1]format=gbrp,lutrgb=r='clip(val*{gr:.4f},0,255)'"
        f":g='clip(val*{gg:.4f},0,255)':b='clip(val*{gb:.4f},0,255)'[b0];"
        + (f"{lv}[by][df2]blend=all_mode=subtract,format=yuv444p,"
           f"setpts=PTS-STARTPTS,fps={fps}[b]"
           if spec.leveling is not None else
           f"[b0][df2]blend=all_mode=subtract,format=yuv444p,"
           f"setpts=PTS-STARTPTS,fps={fps}[b]"))
    args = ["ffmpeg", "-hide_banner", "-v", "error", "-y"]
    # -ss/-t are INPUT options: they must sit immediately before the source
    # they bound, or ffmpeg applies -t to the still-image input instead.
    # The seek is snapped to the source frame grid and formatted at full
    # precision: f"{x:g}" keeps 6 significant digits, so past ~1000 s it
    # rounds up past the snapped frame and input seek drops that frame.
    from steadycut.render.reframe import format_ts, snap_to_frame
    if start is not None:
        args += ["-ss", format_ts(snap_to_frame(start, source))]
    if duration is not None:
        args += ["-t", format_ts(duration)]
    args += ["-i", str(source)]
    args += ["-framerate", fps, "-loop", "1", "-i", str(dbA),
             "-framerate", fps, "-loop", "1", "-i", str(dbB)]
    if spec.leveling is not None:
        # Looped stills pinned to the video rate (same churn trap as the
        # deflare input); setpts rebase downstream puts them on clock 0.
        args += ["-framerate", fps, "-loop", "1", "-i", str(spec.leveling[0]),
                 "-framerate", fps, "-loop", "1", "-i", str(spec.leveling[1])]
    args += ["-filter_complex", fc,
             "-map", "[a]", "-c:v", "libx264", "-preset", "ultrafast",
             "-crf", "16", "-pix_fmt", "yuv444p"]
    if nframes is not None:
        args += ["-frames:v", str(nframes)]
    args += [str(a_out),
             "-map", "[b]", "-c:v", "libx264", "-preset", "ultrafast",
             "-crf", "16", "-pix_fmt", "yuv444p"]
    if nframes is not None:
        args += ["-frames:v", str(nframes)]
    args += [str(b_out)]
    subprocess.run(args, check=True)
    return a_out, b_out


def sphere_still(source: str, spec: StitchSpec, t: float = 5.0,
                 gain: tuple | None = None,
                 sphere_size=(2048, 1024), keep_equirects_dir=None,
                 repair: bool = False, spans=None) -> Path:
    """One blend-graph equirect still (review/instrument use, not delivery).

    Per-lens v360 fisheye->equirect with each lens's own FOV (the same two
    passes sphere_filtergraph runs), deflare + gain applied like the bake,
    joined by the analytic mask. reframe emits flat only, so scoreboard and
    eye work that needs the sphere comes here. keep_equirects_dir: when set,
    the preprocessed per-lens equirects (A first, B second, production yaw
    convention) are kept there for flow/routing stages sharing the pixels.
    repair: run near-field auto repair (gated, cert-printed) on the merge.
    spans: explicit operator spans (nearfield.load_spans JSON) repaired
    instead of auto detection.
    """
    import numpy as np
    from steadycut.render.sphere_maps import blend_weight
    cv2 = __import__("cv2")
    w, h = sphere_size
    g = gain or measure_gain(source, t)  # stills match the bake
    with tempfile.TemporaryDirectory() as tmp:
        ea, eb = lens_equirects(source, spec, g, t, tmp, sphere_size,
                                keep_dir=keep_equirects_dir,
                                lens_centers=spec.lens_centers)
        wgt, _ = blend_weight(w, h, spec.ramp_deg, spec.lens_fov_a,
                                spec.lens_fov_b,
                                seam_bias_deg=getattr(
                                    spec, "seam_bias_deg", 0.0))
        if getattr(spec, "seam", "meridian") == "routed":
            # route on uncorrected pixels (texture cost is tone-blind),
            # then every stage below shares the routed weight
            from steadycut.render.seam_route import (route_both,
                                                    route_weight)
            if spec.seam_path:
                polys = load_polylines(spec.seam_path)
            else:
                polys = route_both(ea.astype(np.uint8),
                                   eb.astype(np.uint8))
                print(f"CLI| routed seams: " +
                      ", ".join(f"{s}:{np.median(p):.0f}" +
                                f"(range {p.min():.0f}-{p.max():.0f})"
                                for s, p in sorted(polys.items())))
            if polys:
                from steadycut.render.sphere_maps import offset_polylines
                polys = offset_polylines(
                    polys, getattr(spec, "seam_bias_deg", 0.0), w)
                wgt = route_weight(polys, wgt)
        w3 = wgt[:, :, None]
        if ea.shape[:2] != (h, w):
            ea = cv2.resize(ea, (w, h))
        if eb.shape[:2] != (h, w):
            eb = cv2.resize(eb, (w, h))
        # Merge polarity mirrors the serving graph: maskedmerge white selects
        # the SECOND input ([c][d][e] = A, B, mask, so 255 shows B). The mask
        # PNG is 255 at sphere front (x=0) where B's yaw-180 equirect carries
        # the content; wgt is 1.0 on A's sphere hemisphere. Both conventions
        # are pinned in test_sphere_maps/test_stitch — touch neither blindly.
        from steadycut.render.nearfield import (edge_flatten,
                                                elevation_gain,
                                                eroded_validity,
                                                lens_validity,
                                                multiband_merge,
                                                residual_level)
        lumA = ea.mean(axis=2) if ea.ndim == 3 else ea
        lumB = eb.mean(axis=2) if eb.ndim == 3 else eb
        vA, vB = eroded_validity(lumA, color=ea), eroded_validity(lumB,
                                                                  color=eb)
        ea, eb, _ginfo = elevation_gain(ea, eb, wgt, vA, vB)
        ea, eb, _einfo = edge_flatten(ea, eb, wgt, vA, vB)
        ea, eb, _linfo = residual_level(ea, eb, wgt, vA, vB)
        # clip before every uint8 cast: elevation_gain clips its own
        # output, but the later stages can re-exceed 255 near a seam,
        # and an unclipped cast wraps instead of saturating
        ea8 = np.clip(ea, 0, 255).astype(np.uint8)
        eb8 = np.clip(eb, 0, 255).astype(np.uint8)
        anA, anB = lens_validity(h, w, spec.lens_fov_a, spec.lens_fov_b)
        img = multiband_merge(ea8, eb8,
                              wgt, vA, vB, analyticA=anA, analyticB=anB)
        if spans or repair:
            from steadycut.render.nearfield import (auto_repair, load_spans,
                                                    repair_spans)
            if spans:
                parsed = load_spans(spans) if isinstance(spans, str) else spans
                img = repair_spans(ea8, eb8,
                                   wgt, parsed, spec.lens_fov_a,
                                   spec.lens_fov_b,
                                   seam_bias_deg=getattr(
                                       spec, "seam_bias_deg", 0.0))
                print(f"CLI| nearfield {len(parsed)} explicit spans repaired")
            else:
                img_r, ncert = auto_repair(ea8, eb8, wgt,
                                           spec.lens_fov_a, spec.lens_fov_b,
                                           seam_bias_deg=getattr(
                                               spec, "seam_bias_deg", 0.0))
                # None = nothing actionable: keep the multiband img
                # (auto_repair must never single-band over it).
                if img_r is not None:
                    img = img_r
                for s in ncert["spans"]:
                    print(f"CLI| nearfield seam {s['seam']} rect {s['rect']}"
                          f" dx {s['dx']} votes {s['votes']}: {s['action']}")
        dst = (cache_dir() /
               _bounded_name(f"still_{Path(source).stem}_t{t:g}_"
                             f"F{spec.lens_fov_a:g}-{spec.lens_fov_b:g}"
                             f"{_roll_token(getattr(spec, 'roll_b_deg', 0.0))}"
                             f"{_yaw_token(getattr(spec, 'yaw_b_deg', 0.0))}"
                             f"{_seam_bias_token(getattr(spec, 'seam_bias_deg', 0.0))}"
                             f"_R{spec.ramp_deg:g}"
                             f"_S{getattr(spec, 'seam', 'meridian')}.png"))
        cv2.imwrite(str(dst), img)
        return dst


def lens_equirects(source, spec, gain, t, tmp, sphere_size=(2048, 1024),
                   keep_dir=None, lens_centers=None):
    """Shared first half of sphere_still: per-lens extract, per-lens deflare,
    gain, rim, v360 to equirect. Returns (ea, eb) float32 BGR. tone_fields
    and sphere_still share it so video and stills correct identically.
    keep_dir: when set, the per-lens equirects are kept there (eqA/eqB).
    lens_centers: optional ((cx0, cy0), (cx1, cy1)) image-circle centers
    in lens-frame pixels; the frame is translated so the circle is
    centered before v360 (which assumes a centered circle). None =
    legacy unshifted behavior."""
    import numpy as np
    import subprocess
    cv2 = __import__("cv2")
    w, h = sphere_size
    for trk in (0, 1):
        out = f"{tmp}/lens{trk}.png"
        subprocess.run(
            f"ffmpeg -hide_banner -v error -ss {t} -i {source} "
            f"-map 0:v:{trk} -frames:v 1 -y {out}",
            shell=True, check=True, timeout=120)
    a = cv2.imread(f"{tmp}/lens0.png")
    b = cv2.imread(f"{tmp}/lens1.png")
    if lens_centers is not None:
        # center each image circle before v360 (which assumes a centered
        # circle). Constant-black border, matching the verified probe;
        # the rim band it touches is discarded by validity downstream.
        ah, aw = a.shape[:2]
        for idx, (img, (cx, cy)) in enumerate(
                ((a, lens_centers[0]), (b, lens_centers[1]))):
            M = np.array([[1, 0, aw / 2 - cx], [0, 1, ah / 2 - cy]],
                         np.float32)
            shifted = cv2.warpAffine(img, M, (aw, ah),
                                     flags=cv2.INTER_LINEAR,
                                     borderMode=cv2.BORDER_CONSTANT,
                                     borderValue=0)
            if idx == 0:
                a = shifted
            else:
                b = shifted
    scl = spec.deflare_scale
    if scl is None:
        scl = measure_deflare_scale(source, spec.deflare_poly, t)
    if not isinstance(scl, (tuple, list)):
        scl = (float(scl), float(scl))
    dbA = cv2.imread(str(deflare_frame(
        spec.lens_fov_a, spec.deflare_poly, scl[0])))[:, :, 0]
    dbB = cv2.imread(str(deflare_frame(
        spec.lens_fov_b, spec.deflare_poly, scl[1])))[:, :, 0]
    if dbA.shape[:2] != a.shape[:2]:
        dbA = cv2.resize(dbA, (a.shape[1], a.shape[0]))
    if dbB.shape[:2] != a.shape[:2]:
        dbB = cv2.resize(dbB, (a.shape[1], a.shape[0]))
    a = a.astype(np.float32)
    a[:, :, 0] = np.clip(a[:, :, 0] - dbA.astype(np.float32), 0, 255)
    b = np.clip(b.astype(np.float32) *
                np.array(gain, np.float32), 0, 255)
    b[:, :, 0] = np.clip(b[:, :, 0] - dbB.astype(np.float32), 0, 255)
    from steadycut.render.rim import rim_blue_correct
    a = rim_blue_correct(a.astype(np.uint8)).astype(np.float32)
    b = rim_blue_correct(b.astype(np.uint8)).astype(np.float32)
    cv2.imwrite(f"{tmp}/pa.png", a.astype(np.uint8))
    cv2.imwrite(f"{tmp}/pb.png", b.astype(np.uint8))
    eq = []
    roll_b = _roll_suffix(getattr(spec, "roll_b_deg", 0.0))
    yaw_b = _yaw_b_param(getattr(spec, "yaw_b_deg", 0.0))
    for tag, fov, yaw, roll in (("pa", spec.lens_fov_a, 0, ""),
                                ("pb", spec.lens_fov_b, yaw_b, roll_b)):
        q = f"{tmp}/eq_{tag}.png"
        eq.append(q)
        subprocess.run(
            f"ffmpeg -hide_banner -v error -i {tmp}/{tag}.png -vf "
            f"\"v360=input=fisheye:output=e:ih_fov={fov}:iv_fov={fov}"
            f":yaw={yaw:g}{roll}:w={w}:h={h}\" -frames:v 1 -y {q}",
            shell=True, check=True, timeout=120)
    ea = cv2.imread(eq[0]).astype(np.float32)
    eb = cv2.imread(eq[1]).astype(np.float32)
    if keep_dir is not None:
        import shutil
        from pathlib import Path as _P
        kd = _P(keep_dir)
        kd.mkdir(parents=True, exist_ok=True)
        shutil.copy(eq[0], kd / "eqA.png")
        shutil.copy(eq[1], kd / "eqB.png")
    return ea, eb



def tone_fields(source: str, spec, gain: tuple, t: float,
                sphere_size=(2048, 1024)):
    """Per-window static tone corrections for the VIDEO path (cached/file+t).

    The still path corrects per frame in numpy (elevation_gain +
    edge_flatten + residual_level); video cannot afford per-frame
    Python, so the same stages run ONCE on a representative frame
    and the corrections ride as four looped stills (pos/neg per
    lens: blend has no signed pixels), subtracted in
    sphere_filtergraph like the leveling lobes. AE drift across a
    window is small; static is honest. Returns
    (posA, negA, posB, negB) Paths + info dict.
    """
    import numpy as np
    import tempfile
    cv2 = __import__("cv2")
    key_src = (f"{Path(source).resolve()}|{Path(source).stat().st_size}"
               f"|{round(t, 1)}|tone|{spec.lens_fov_a:g}_{spec.lens_fov_b:g}"
               f"|ramp{spec.ramp_deg:g}|cen{spec.lens_centers}")
    _rb = getattr(spec, "roll_b_deg", 0.0)
    if _rb:
        key_src += f"|roll{_rb:g}"
    _yb = getattr(spec, "yaw_b_deg", 0.0)
    if _yb:
        key_src += f"|yaw{_yb:g}"
    _sb = getattr(spec, "seam_bias_deg", 0.0)
    if _sb:
        key_src += f"|seambias{_sb:g}"
    # unconditional: lobe content changes at the second seam for
    # every spec (see _tone_field_name); a pre-two-seam gains.json
    # entry must never hit and serve one-seam lobes
    key_src += "|tone2seam"
    # unconditional, same reasoning: the elevation stage's B lobe
    # is part of every fit's content (see _tone_field_name); the
    # version bump excludes lobes fitted before the clip/cap
    key_src += "|toneelevgain2"
    try:
        db = None
        cache = cache_dir() / "gains.json"
        db = json.loads(cache.read_text()) if cache.exists() else {}
        if key_src in db and all((cache_dir() / f).exists()
                                 for f in db[key_src]["files"]):
            return tuple(cache_dir() / f for f in db[key_src]["files"]), \
                db[key_src]["info"]
    except (OSError, ValueError):
        db = {}
    with tempfile.TemporaryDirectory() as tmp:
        ea, eb = lens_equirects(source, spec, gain, t, tmp, sphere_size)
        w, h = sphere_size
        from steadycut.render.sphere_maps import blend_weight
        from steadycut.render.nearfield import (edge_flatten,
                                                elevation_gain,
                                                eroded_validity,
                                                residual_level)
        wgt, _ = blend_weight(w, h, spec.ramp_deg, spec.lens_fov_a,
                              spec.lens_fov_b,
                              seam_bias_deg=getattr(
                                  spec, "seam_bias_deg", 0.0))
        vA = eroded_validity(ea.mean(axis=2), color=ea)
        vB = eroded_validity(eb.mean(axis=2), color=eb)
        # elevation first, measured on the raw equirects (see
        # elevation_gain): on copies, so ea/eb stay the pre-tone
        # originals the lobe diff below is taken against
        ea1, eb1, ginfo = elevation_gain(ea.copy(), eb.copy(), wgt, vA, vB)
        ea2, eb2, einfo = edge_flatten(ea1, eb1, wgt, vA, vB)
        ea3, eb3, linfo = residual_level(ea2, eb2, wgt, vA, vB)
        info = {"elev": ginfo, "edge": einfo, "level": linfo}
        outs = []
        for tag, before, after in (("toneA", ea, ea3), ("toneB", eb, eb3)):
            corr = after - before
            for nm, part in (("pos", np.clip(corr, 0, 255)),
                             ("neg", np.clip(-corr, 0, 255))):
                p = (cache_dir() /
                     _bounded_name(_tone_field_name(
                         Path(source).stem, t, tag, nm, _sb)))
                cv2.imwrite(str(p), part.astype(np.uint8))
                outs.append(p)
    try:
        if db is not None:
            db[key_src] = {"files": [f.name for f in outs], "info": info}
            (cache_dir() / "gains.json").write_text(json.dumps(db))
    except (OSError, ValueError):
        pass
    return tuple(outs), info


def measure_step_on_seam(img, seam, plateau=(10, 40), width=2048):
    """Tone step across one seam on an in-memory frame: right-plateau
    median minus left, per channel (B,G,R signed). Plateaus avoid the
    ramp core. seam is a meridian column (int) or a per-row polyline
    array in width-2048 coordinates (routed delivery); the plateaus
    follow the delivered seam either way."""
    import numpy as np
    f = np.asarray(img, dtype=np.float32)
    h, w = f.shape[:2]
    sx = w / width
    p0, p1 = plateau
    if np.ndim(seam) == 0:
        x = int(float(seam) * sx)
        left = np.median(f[:, x - p1:x - p0].reshape(-1, 3), axis=0)
        right = np.median(f[:, x + p0:x + p1].reshape(-1, 3), axis=0)
    else:
        xs = (np.asarray(seam, dtype=float) * sx).astype(int)
        rows = np.arange(h)
        xl0 = np.clip(xs - p1, 0, w - 1)
        xl1 = np.clip(xs - p0, 0, w - 1)
        xr0 = np.clip(xs + p0, 0, w - 1)
        xr1 = np.clip(xs + p1, 0, w - 1)
        lv, rv = [], []
        for y in range(h):
            if xl1[y] > xl0[y]:
                lv.append(f[y, xl0[y]:xl1[y]])
            if xr1[y] > xr0[y]:
                rv.append(f[y, xr0[y]:xr1[y]])
        left = np.median(np.concatenate(lv).reshape(-1, 3), axis=0)
        right = np.median(np.concatenate(rv).reshape(-1, 3), axis=0)
    return [round(float(v), 2) for v in (right - left)]


def measure_step_on_seam_per_row(img, seam, plateau=(10, 40), width=2048):
    """Per-row tone step across one seam: median over rows of the
    per-row plateau diff (right-plateau row median minus left, per
    channel), the B-decider instrument. Pairing each row with itself
    keeps elevation/azimuth gradients that move every row together
    out of the step: the pooled form above takes one median per side
    over all rows, so a gradient can move the two pooled medians to
    different rows and read tens of DN of gradient as a seam step.
    seam/plateau/width follow measure_step_on_seam; plateau columns
    outside the frame are dropped per row, never wrapped. This is
    the cert-only leveling probe: logged in the certificate, applied
    nowhere (the pooled step still feeds the leveling refusal gate
    until the leveling field is re-verified per seam)."""
    import warnings

    import numpy as np
    f = np.asarray(img, dtype=np.float32)
    h, w = f.shape[:2]
    sx = w / width
    p0, p1 = plateau
    if np.ndim(seam) == 0:
        xs = np.full(h, int(float(seam) * sx))
    else:
        xs = (np.asarray(seam, dtype=float) * sx).astype(int)
    rows = np.arange(h)[:, None]

    def _row_medians(off0, off1):
        idx = xs[:, None] + np.arange(off0, off1)[None, :]
        valid = (idx >= 0) & (idx < w)
        vals = f[rows, np.clip(idx, 0, w - 1)]
        if valid.all():
            return np.median(vals, axis=1)
        vals[~valid] = np.nan
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return np.nanmedian(vals, axis=1)

    diffs = _row_medians(p0, p1) - _row_medians(-p1, -p0)
    diffs = diffs[~np.isnan(diffs).any(axis=1)]
    if not len(diffs):
        raise ValueError("no row has both plateaus on the seam")
    return [round(float(v), 2) for v in np.median(diffs, axis=0)]


def video_step_probe(eqA, eqB, wgt, seams=(512, 1536), polylines=None,
                     plateau=(10, 40)):
    """Single-band merge of delivered per-lens equirects + step measured
    at the delivered seam. This is the frame the video merge applies
    (single-band maskedmerge), not the multiband still: the step the
    leveling stage must actually correct. Returns ({key: step},
    merged, {key: per_row_step}).
    Keys are meridian ints, or tuples of the routed polyline (hashable;
    leveling_frames accepts per-row arrays). plateau forwards to
    measure_step_on_seam (the CLI narrows it under seam bias so the
    B-side window stays out of lens B's rim fringe). Returns
    (steps, merged, per_row_steps): steps is the pooled estimator
    the leveling refusal gate consumes (unchanged); per_row_steps
    is measure_step_on_seam_per_row on the same merged frame, for
    the certificate only -- nothing is applied from it. The per-row
    pass is guarded: a failure there (degenerate geometry no row
    spans) records None for that seam and logs the reason, while the
    pooled steps return unchanged -- a cert-only measurement must
    never abort the serving probe."""
    import numpy as np
    w3 = np.asarray(wgt, dtype=np.float32)[..., None]
    A = np.asarray(eqA, dtype=np.float32)
    B = np.asarray(eqB, dtype=np.float32)
    merged = (A * (1 - w3) + B * w3).astype(np.uint8)
    out = {}
    per_row = {}
    for s in seams:
        if polylines and s in polylines:
            seam = np.asarray(polylines[s], dtype=float)
            key = tuple(float(v) for v in seam)
        else:
            seam, key = s, s
        out[key] = measure_step_on_seam(merged, seam, plateau=plateau)
        try:
            per_row[key] = measure_step_on_seam_per_row(
                merged, seam, plateau=plateau)
        except Exception as exc:
            per_row[key] = None
            print(f"CLI| WARNING per-row probe seam {s} failed "
                  f"({exc}); pooled step unchanged")
    return out, merged, per_row


def probe_plateau_for_bias(fov_a: float, fov_b: float, seam_bias_deg: float,
                           ramp_deg: float = 4.0, w: int = 2048,
                           onset_a=None, onset_b=None):
    """Plateau window (inner, outer) px for the biased leveling probe.

    The probe must measure the tone step across the ramp, just
    outside it. On the rising side the window reaches toward the
    lens whose incidence grows with the bias (B for positive bias,
    A for negative), at incidence 90+|bias|+outer_px*360/w. That
    reach must stay out of two things: the lens's fitted FOV edge
    (coverage) and its measured rim-fringe onset (past the onset
    the window reads fringe colour as a tone step and leveling
    refuses on a healthy seam). So the outer edge is derived from
    whichever headroom binds first, each with its margin: 1.5 deg
    inside the fitted FOV edge, and -- when the caller supplies
    the body's measured onsets -- 0.5 deg inside the rising lens's
    onset (onsets are threshold crossings with sub-degree scatter;
    the guard keeps the reach strictly below the onset). The inner
    edge sits just outside the serving ramp half width. Returns
    None when no such window exists (bias at a limit): callers
    refuse rather than measure fringe. At bias 0 the historical
    (10, 40) stands (this helper is only consulted for nonzero
    bias); without onset data the FOV-edge rule alone applies.
    """
    import math

    if not seam_bias_deg:
        return (10, 40)
    px_per_deg = float(w) / 360.0
    inner = int(math.ceil((float(ramp_deg) / 2.0) * px_per_deg)) + 2
    bias = abs(float(seam_bias_deg))
    if seam_bias_deg > 0:
        fov_head = float(fov_b) / 2.0 - (90.0 + bias)
        onset = onset_b
    else:
        fov_head = float(fov_a) / 2.0 - (90.0 + bias)
        onset = onset_a
    outer_deg = fov_head - 1.5
    if onset is not None:
        try:
            onset_head = float(onset) - (90.0 + bias)
        except (TypeError, ValueError):
            onset_head = None
        if onset_head is not None and onset_head == onset_head:
            outer_deg = min(outer_deg, onset_head - 0.5)
    outer = int(outer_deg * px_per_deg)
    if outer < inner + 4:
        return None
    return (inner, outer)


def measure_step(still_path, width=2048, seams=(512, 1536),
                 plateau=(10, 40)) -> dict:
    """Tone step across each seam: right-plateau median minus left, per
    channel (B,G,R signed). Plateaus avoid the ramp core."""
    import numpy as np
    cv2 = __import__("cv2")
    img = cv2.imread(str(still_path)).astype(np.float32)
    h, w = img.shape[:2]
    out = {}
    for s in seams:
        x = int(s * w / width)
        p0a, p0b, p1a, p1b = x - plateau[1], x - plateau[0], x + plateau[0], \
            x + plateau[1]
        left = np.median(img[:, p0a:p0b].reshape(-1, 3), axis=0)
        right = np.median(img[:, p1a:p1b].reshape(-1, 3), axis=0)
        out[s] = [round(float(v), 2) for v in (right - left)]
    return out


def measure_step_per_row(still_path, width=2048, seams=(512, 1536),
                         plateau=(10, 40)) -> dict:
    """Per-row tone step across each seam on a still (see
    measure_step_on_seam_per_row). Cert-only counterpart of
    measure_step for the meridian-fallback leveling path."""
    import numpy as np
    cv2 = __import__("cv2")
    img = cv2.imread(str(still_path)).astype(np.float32)
    return {s: measure_step_on_seam_per_row(
        img, s, plateau=plateau, width=width) for s in seams}


def leveling_fallback_steps(still_path, seam_bias_deg: float = 0.0,
                            **kw) -> dict:
    """Fallback tone-step measurement for leveling (meridian still).

    measure_step reads at the unbiased meridians (512/1536,
    plateau (10, 40)) and leveling_frames feathers at those same
    columns. Under a nonzero seam bias the delivered seam sits
    bias_px away, so the fallback would measure the wrong place
    and paint the correction on the wrong seam. It therefore
    refuses loudly under bias (ValueError; the CLI cert records
    leveling not applied) instead of measuring at the unbiased
    seams. At bias 0 it delegates to measure_step unchanged.
    """
    if seam_bias_deg:
        raise ValueError(
            f"leveling fallback refused under seam bias "
            f"{float(seam_bias_deg):g} deg: the meridian fallback "
            f"measures/feathers at the unbiased seams, not the "
            f"biased delivered seam")
    return measure_step(still_path, **kw)


STEP_LIMIT_DN = 8.0  # larger means geometry is wrong: fall back, don't paint


def leveling_frames(spec: StitchSpec, steps: dict, size=2880, w=2048,
                    feather_px=48) -> tuple:
    """Seam-ramp correction frames for the lens-B track (deflare-style).

    steps: {seam_x: [dB, dG, dR]} in sphere pixels at width w. The full step
    rides on track B (asymmetric, deflare precedent): corr = s*f, f a cosine
    falloff peaking at the seam, split into pos/neg unsigned frames for the
    add/subtract blends. Returns (pos_path, neg_path, cert); steps above
    STEP_LIMIT_DN fall back (no frames + flag, never paint broken geometry).
    seam_xs may be a per-row polyline array (routed seams, Phase 3).

    Frame note: step keys (meridian ints and routed polylines alike) are
    measured on the delivered/v360 frame (O), while lens_to_sphere(back=True)
    returns analytic (AN) coords; the two frames differ by half a panorama,
    O = (AN + w/2) % w. Comparing bare AN sx against O keys puts each
    seam's feather on the opposite seam, so the comparison is made in O.
    """
    import hashlib
    import numpy as np
    from steadycut.render.sphere_maps import lens_to_sphere
    cv2 = __import__("cv2")
    cert = {"seams": {str(k): v for k, v in steps.items()},
            "seam_bias_deg": float(getattr(spec, "seam_bias_deg", 0.0))}
    worst = max(abs(v) for s in steps.values() for v in s)
    if worst > STEP_LIMIT_DN:
        cert.update({"applied": False,
                     "reason": f"step {worst:.1f} DN > {STEP_LIMIT_DN} DN: "
                               "geometry suspect, leveling refused"})
        return None, None, cert
    sx, _, valid = lens_to_sphere(spec.lens_fov_b, size=size, w=w,
                                  h=w // 2, back=True,
                                  roll_b_deg=getattr(spec, "roll_b_deg",
                                                     0.0),
                                  yaw_b_deg=getattr(spec, "yaw_b_deg",
                                                    0.0))
    sx_o = (sx + w / 2) % w  # analytic coords -> O (delivered) frame
    # Per-seam feathers (never one combined f: steps differ per seam and a
    # shared feather mixes them — measured: 1536's +6 leaked into 512's -5).
    # Factor 1, deliberately NOT 2: a feather-localized op softens the seam-
    # center hairline but cannot move plateaus (and symmetric ± cancels at
    # w=0.5). Plateau steps belong to per-clip gain matching; this only
    # takes the edge off the center. f peaks 1.0 at the seam.
    corr = np.zeros((size, size, 3), np.float32)
    for s, st in steps.items():
        if np.ndim(s) == 0:
            d = np.abs(sx_o - float(s) * w / 2048)
        else:
            arr = np.asarray(s, dtype=float)
            rows = np.clip((np.arange(sx_o.shape[0]) * len(arr)
                            // sx_o.shape[0]), 0, len(arr) - 1)
            d = np.abs(sx_o - arr[rows][:, None] * w / 2048)
        d = np.minimum(d, w - d)  # wrap at the x=0 meridian
        f = np.where(d < feather_px,
                     0.5 * (1 + np.cos(np.pi * d / feather_px)), 0.0)
        f = np.where(valid, f, 0.0)
        corr += np.array(st, np.float32) * f[:, :, None]
    pos = np.clip(corr, 0, 255).astype(np.uint8)
    neg = np.clip(-corr, 0, 255).astype(np.uint8)
    # Key carries the O-frame version token plus the seam identities: the
    # pre-fix key omitted both. Both transports rewrite their PNGs on
    # every call, so the token protects concurrent runs / other cache
    # readers against a pre-fix swapped frame under a stale name, not a
    # sequential rerun (which overwrites anyway). Polyline identity hashes
    # the float32 bytes (as save_polylines does): str(ndarray) elides the
    # middle beyond 1000 elements, so polylines differing only mid-array
    # would collide under one key.
    seam_sig = "_".join(
        str(s) if np.ndim(s) == 0 else
        "p" + hashlib.sha1(np.asarray(s, np.float32).tobytes())
        .hexdigest()[:8]
        for s in steps)
    key = (f"{spec.lens_fov_b:g}_oframe2_{len(steps)}seam_{seam_sig}_"
           + "_".join(f"{v:+.1f}" for s in steps.values() for v in s)
           + _roll_token(getattr(spec, "roll_b_deg", 0.0))
           + _yaw_token(getattr(spec, "yaw_b_deg", 0.0))
           + _seam_bias_token(getattr(spec, "seam_bias_deg", 0.0)))
    pp = cache_dir() / _bounded_name(f"level_pos_{key}_{size}.png")
    np_ = cache_dir() / _bounded_name(f"level_neg_{key}_{size}.png")
    cv2.imwrite(str(pp), pos)
    cv2.imwrite(str(np_), neg)
    cert.update({"applied": True, "worst_dn": round(float(worst), 2)})
    cert["roll_b_deg"] = float(getattr(spec, "roll_b_deg", 0.0))
    cert["yaw_b_deg"] = float(getattr(spec, "yaw_b_deg", 0.0))
    cert["seam_bias_deg"] = float(getattr(spec, "seam_bias_deg", 0.0))
    return pp, np_, cert


def sphere_delta_to_lens(spec: StitchSpec, delta, size=2880) -> tuple:
    """Map a sphere-space RGB correction delta onto the lens-B track.

    delta: float32 (h, w, 3) sphere still (e.g. flow-corrected B minus B).
    Inverse-samples through lens_to_sphere so the correction rides the
    existing bake blends (same mechanism as leveling) instead of requiring
    an own-remap sphere bake (unneeded: the existing blends already
    carry it). Returns
    (pos_frame, neg_frame) uint8 paths; zero delta yields empty frames.

    Frame note: delta is in the delivered/v360 frame (O), while
    lens_to_sphere(back=True) returns analytic (AN) coords; the frames
    differ by half a panorama, O = (AN + dw/2) % dw. Sampling the delta
    at bare AN sx delivers each correction to the opposite seam, so the
    sample x is shifted into O.
    """
    import numpy as np
    from steadycut.render.sphere_maps import lens_to_sphere
    cv2 = __import__("cv2")
    dh, dw = delta.shape[:2]
    sx, sy, valid = lens_to_sphere(spec.lens_fov_b, size=size, w=dw, h=dh,
                                   back=True,
                                   roll_b_deg=getattr(spec, "roll_b_deg",
                                                      0.0),
                                   yaw_b_deg=getattr(spec, "yaw_b_deg",
                                                     0.0))
    sx_o = (sx + dw / 2) % dw  # analytic coords -> O (delivered) frame
    lens = cv2.remap(delta.astype(np.float32), sx_o, sy, cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    lens = np.where(valid[:, :, None], lens, 0.0)
    pos = np.clip(lens, 0, 255).astype(np.uint8)
    neg = np.clip(-lens, 0, 255).astype(np.uint8)
    # Version + delta-shape token: the pre-fix key carried neither. Both
    # transports rewrite their PNGs on every call, so the token protects
    # concurrent runs / other cache readers against a pre-fix swapped
    # frame under a stale name, not a sequential rerun (overwritten anyway).
    key = (f"{spec.lens_fov_b:g}_delta_oframe2_{dw}x{dh}_{size}"
           + _roll_token(getattr(spec, "roll_b_deg", 0.0))
           + _yaw_token(getattr(spec, "yaw_b_deg", 0.0))
           + _seam_bias_token(getattr(spec, "seam_bias_deg", 0.0)))
    pp = cache_dir() / _bounded_name(f"flow_pos_{key}.png")
    nn = cache_dir() / _bounded_name(f"flow_neg_{key}.png")
    cv2.imwrite(str(pp), pos)
    cv2.imwrite(str(nn), neg)
    return pp, nn


def save_polylines(polylines: dict) -> Path:
    """Cache Viterbi polylines under a content hash; spec carries the path."""
    import hashlib
    import numpy as np
    key = hashlib.sha1(np.concatenate(
        [np.asarray(v, dtype=np.float32).ravel()
         for _, v in sorted(polylines.items())]).tobytes()).hexdigest()[:12]
    dst = cache_dir() / _bounded_name(f"seam_{key}.npz")
    if not dst.exists():
        np.savez(dst, **{str(k): np.asarray(v, dtype=np.float32)
                         for k, v in polylines.items()})
    return dst


def load_polylines(path) -> dict | None:
    import numpy as np
    try:
        z = np.load(str(path))
        return {int(k): np.asarray(z[k], dtype=float) for k in z.files}
    except Exception:
        return None


def _merge_rects(rects):
    """Bounding-box union of overlapping (within feather) rects."""
    merged = []
    for (y0, y1, x0, x1) in sorted(rects):
        hit = None
        for i, (my0, my1, mx0, mx1) in enumerate(merged):
            if (y0 <= my1 + 12 and my0 <= y1 + 12
                    and x0 <= mx1 + 12 and mx0 <= x1 + 12):
                hit = i
                break
        if hit is None:
            merged.append([y0, y1, x0, x1])
        else:
            m = merged[hit]
            m[0], m[1] = min(m[0], y0), max(m[1], y1)
            m[2], m[3] = min(m[2], x0), max(m[3], x1)
    return [tuple(m) for m in merged]


SEGMENT_S = 4.0  # cert trim cadence: probes every 1 s inside a <=4 s
# segment stay inside the +-2 s window a trim rect persists for

PROBE_CACHE_MAX = 32  # bounded in-process probe cache (entries); oldest
# evicted first. Validity pairs are stored bit-packed (~1/8 the bytes).
_PROBE_CACHE: dict = {}


def _probe_cache_key(source, spec, gain, t, sphere_size, rim_bin):
    """Probe identity: source + spec/gain/optics + probe instant + size.

    Covers every input that changes the extracted equirect pair or the
    cert: resolved source path with its (st_mtime_ns, st_size) stamp,
    lens FOVs, ramp, rim bin, trim_certs flag, seam/polyline id,
    deflare poly/scale, lens centres, gain, sphere size, and the probe
    time itself. The mtime/size stamp keeps a file replaced at the
    same path from serving a replaced file's probes. If the source
    cannot be stat'ed the key is None: callers skip cache lookup and
    store entirely rather than keying on path alone (a same-path
    replacement would then collide). Failed probes are never cached,
    so a transient extraction failure can succeed on retry.
    """
    try:
        p = Path(source)
        st = p.stat()
        src = str(p.resolve())
    except Exception:
        return None
    def _ser(v):
        if isinstance(v, (list, tuple)):
            return tuple(_ser(x) for x in v)
        if isinstance(v, float):
            return repr(v)
        return v
    return (src, (st.st_mtime_ns, st.st_size), float(t), tuple(sphere_size), rim_bin,
            bool(getattr(spec, "trim_certs", True)),
            _ser(getattr(spec, "lens_fov_a", None)),
            _ser(getattr(spec, "lens_fov_b", None)),
            _ser(getattr(spec, "roll_b_deg", 0.0)),
            _ser(getattr(spec, "yaw_b_deg", 0.0)),
            _ser(getattr(spec, "seam_bias_deg", 0.0)),
            _ser(getattr(spec, "ramp_deg", None)),
            _ser(getattr(spec, "seam", None)),
            _ser(getattr(spec, "seam_path", None)),
            _ser(getattr(spec, "deflare_poly", None)),
            _ser(getattr(spec, "deflare_scale", None)),
            _ser(getattr(spec, "lens_centers", None)),
            _ser(tuple(gain)) if gain is not None else None)


def _probe_cache_get(key, shape):
    """Cached probe result or None. Validity returned unpacked.

    A None key (unstat-able source) is a miss by construction: the
    caller probes fresh and _probe_cache_put stores nothing.
    """
    if key is None:
        return None
    import numpy as np
    hit = _PROBE_CACHE.get(key)
    if hit is None:
        return None
    validity = None
    if hit.get("validity_packed") is not None:
        pa, pb = hit["validity_packed"]
        h, w = shape
        validity = (np.unpackbits(pa)[:h * w].reshape(h, w).astype(bool),
                    np.unpackbits(pb)[:h * w].reshape(h, w).astype(bool))
    return {"rects": [tuple(r) for r in hit["rects"]],
            "spans": [dict(s) for s in hit["spans"]],
            "validity": validity}


def _probe_cache_put(key, rects, spans, validity):
    if key is None:  # unstat-able source: no-cache (see _probe_cache_key)
        return
    import numpy as np
    packed = None
    if validity is not None:
        packed = (np.packbits(np.asarray(validity[0], bool).ravel()),
                  np.packbits(np.asarray(validity[1], bool).ravel()))
    _PROBE_CACHE[key] = {"rects": [tuple(r) for r in rects],
                         "spans": [dict(s) for s in spans],
                         "validity_packed": packed}
    while len(_PROBE_CACHE) > PROBE_CACHE_MAX:
        _PROBE_CACHE.pop(next(iter(_PROBE_CACHE)), None)


def segment_trim_masks(source, spec, gain, start, duration, fps,
                       sphere_size=(2048, 1024)):
    """Serving mask for a render window, cert-trimmed per <=4 s segment.

    Wraps the existing bake cadence instead of segmenting the render:
    the lens tracks, deflare/rim carrier and reframe still run as one
    ffmpeg invocation over [start, start+duration]; only the mask
    changes per segment. <=4 s windows return one trimmed mask PNG.
    Longer windows return a lossless (ffv1) mask track at the source
    frame rate whose frames carry each segment's mask in order, so
    maskedmerge consumes the same sequence the framesync pairs with
    output frames (frame 0 = window start, the snapped bake start the
    caller passes in). PTS/fps/resolution of the render are untouched.

    `start` is the EFFECTIVE SNAPPED bake start (the frame the bake
    actually begins on), never the raw requested seek: segment edges
    and probe instants are measured from it. `start=None` means the
    bake begins at frame 0, i.e. effective start 0.0 -- it must never
    be read as a representative-frame guess (a 5.0 default
    would mis-time every probe/edge of an unbounded-start bake by 5 s).
    A negative start has no bake-relative meaning and is refused
    loudly (ValueError) rather than silently clamped.

    Probe results are cached in-process (PROBE_CACHE_MAX entries,
    keyed by _probe_cache_key: source path+mtime/size stamp, spec
    identity incl rim bin / trim_certs / FOVs, gain, size, probe t;
    an unstat-able source skips the cache; validity bit-packed).
    A repeated segment or re-render in the same process reuses the
    cached rects/spans/validity instead of re-extracting (~seconds
    per probe of ffmpeg seek + v360). Failed probes are not cached.

    Per segment: probe instants on a 1 s grid inside the segment
    (s0+0.5, +1.5, ...). A single instant is not enough -- auto_repair
    span actions flip between instants a second apart (the corridor
    double gates warp+trim+patch at its bake instant and fragments
    into skipped spans 0.5 s later), so the segment mask carries the
    union of gated rects over the probes, overlapping rects merged
    to their bounding box. Each probe: lens_equirects at serving
    optics + auto_repair cert detection (the stills repair entry
    point, detection only -- the stills merge itself is never run
    here); gated spans (warp+trim+patch, trim-only) become trim
    rects with the first successful probe's eroded colour validity
    restoring coverage-invalid pixels inside the rects. Skipped
    spans never trim. Rim trim (spec.rim_trim_bin) rides every
    segment mask.

    Failure mode (explicit, never a silent untrimmed bake): if every
    probe in a segment fails (eq extraction or cert), a loud WARNING
    prints, the segment's failed status is recorded in the info
    dict, and that segment falls back to the rim-trimmed routed mask
    without cert rects. Returns (mask_path, info) where info is
    JSON-safe and caller records it in the bake cert.
    """
    import math
    import tempfile
    from fractions import Fraction

    import numpy as np

    fa, fb = spec.lens_fov_a, spec.lens_fov_b
    rim_bin = getattr(spec, "rim_trim_bin", 92)
    w, h = sphere_size
    info = {"rim_trim_bin": rim_bin, "cadence_s": SEGMENT_S,
            "trim_certs": bool(getattr(spec, "trim_certs", True)),
            "roll_b_deg": float(getattr(spec, "roll_b_deg", 0.0)),
            "yaw_b_deg": float(getattr(spec, "yaw_b_deg", 0.0)),
            "seam_bias_deg": float(getattr(spec, "seam_bias_deg", 0.0)),
            "segments": [], "probe_cache": {"hits": 0, "misses": 0}}
    # Effective snapped bake start: None = bake from frame 0 (0.0);
    # never a representative-frame guess. Negative is refused loudly.
    if start is None:
        start0 = 0.0
    else:
        start0 = float(start)
        if start0 < 0:
            raise ValueError(
                f"segment_trim_masks start must be the >=0 snapped bake "
                f"start (None = frame 0), got {start0!r}")
    info["start"] = start0
    polys = None
    if getattr(spec, "seam", None) == "routed" and spec.seam_path:
        try:
            polys = load_polylines(spec.seam_path)
        except Exception:
            polys = None

    def base_mask(rects=(), validity=None):
        return mask_path(fa, spec.ramp_deg, w, h, fb, polylines=polys,
                         rim_trim_bin=rim_bin,
                         roll_b_deg=getattr(spec, "roll_b_deg", 0.0),
                         yaw_b_deg=getattr(spec, "yaw_b_deg", 0.0),
                         seam_bias_deg=getattr(spec, "seam_bias_deg", 0.0),
                         trim_rects=rects, trim_validity=validity)

    if duration is None or float(duration) <= 0:
        info.update({"applied": False,
                     "reason": "no bounded duration: cert trim skipped"})
        return base_mask(), info
    end = start0 + float(duration)
    bounds = []
    t = start0
    while t < end - 1e-9:
        bounds.append((t, min(t + SEGMENT_S, end)))
        t += SEGMENT_S
    from steadycut.render.sphere_maps import blend_weight, routed_weight
    if polys is not None:
        det_wgt, _ = routed_weight(w, h, spec.ramp_deg, fa, fb,
                                   polylines=polys,
                                   seam_bias_deg=getattr(
                                       spec, "seam_bias_deg", 0.0))
    else:
        det_wgt, _ = blend_weight(w, h, spec.ramp_deg, fa, fb,
                                  seam_bias_deg=getattr(
                                      spec, "seam_bias_deg", 0.0))
    seg_masks = []
    for (s0, s1) in bounds:
        entry = {"t0": s0, "t1": s1, "t_mid": (s0 + s1) / 2, "rects": [],
                 "status": "ok", "rim_trim_bin": rim_bin,
                 "probes": []}
        probes = []
        off = 0.5
        while s0 + off < s1 - 0.05:
            probes.append(s0 + off)
            off += 1.0
        if not probes:
            probes = [(s0 + s1) / 2]
        gated, validity, failures = [], None, []
        for t_probe in probes:
            pentry = {"t": t_probe, "status": "ok", "gated_rects": []}
            cache_key = _probe_cache_key(source, spec, gain, t_probe,
                                         sphere_size, rim_bin)
            cached = _probe_cache_get(cache_key, (h, w))
            if cached is not None:
                info["probe_cache"]["hits"] += 1
                pentry["cached"] = True
                pentry["gated_rects"] = [list(r) for r in cached["rects"]]
                pentry["spans"] = cached["spans"]
                gated.extend(cached["rects"])
                if validity is None and cached["validity"] is not None:
                    validity = cached["validity"]
                entry["probes"].append(pentry)
                continue
            info["probe_cache"]["misses"] += 1
            try:
                from steadycut.render.nearfield import (auto_repair,
                                                        eroded_validity,
                                                        lens_validity)
                with tempfile.TemporaryDirectory() as tmp:
                    eq_a, eq_b = lens_equirects(
                        source, spec, gain, t_probe, tmp,
                        sphere_size=sphere_size)
                ea = np.asarray(eq_a, dtype=np.uint8)
                eb = np.asarray(eq_b, dtype=np.uint8)
                if (ea.size == 0 or eb.size == 0 or not ea.any()
                        or not eb.any()):
                    raise ValueError("zero usable eq frames")
                _, cert = auto_repair(ea, eb, det_wgt, fa, fb)
                prects = [tuple(int(v) for v in sp["rect"])
                          for sp in cert.get("spans", [])
                          if sp.get("action") in ("warp+trim+patch",
                                                  "trim-only")]
                pentry["gated_rects"] = [list(r) for r in prects]
                pentry["spans"] = [
                    {"rect": [int(v) for v in sp["rect"]],
                     "action": sp.get("action"), "dx": sp.get("dx")}
                    for sp in cert.get("spans", [])]
                gated.extend(prects)
                model_a, model_b = lens_validity(h, w, fa, fb)
                probe_validity = (
                    eroded_validity(ea.mean(axis=2), color=ea)
                    & model_a,
                    eroded_validity(eb.mean(axis=2), color=eb)
                    & model_b)
                if validity is None:
                    validity = probe_validity
                _probe_cache_put(cache_key, prects, pentry["spans"],
                                 probe_validity)
            except Exception as exc:
                pentry["status"] = f"failed: {exc}"
                failures.append(str(exc))
            entry["probes"].append(pentry)
        rects = _merge_rects(gated)
        if not entry["probes"] or all(
                p["status"] != "ok" for p in entry["probes"]):
            print(f"CLI| WARNING segment cert t={s0:.1f}-{s1:.1f} failed "
                  f"at every probe ({failures[0] if failures else 'no probes'}); "
                  f"segment uses the rim-trimmed routed mask without "
                  f"cert trim")
            entry["status"] = f"failed: {failures[0] if failures else 'no probes'}"
            rects, validity = [], None
        entry["rects"] = [list(r) for r in rects]
        seg_masks.append(base_mask(rects, validity))
        info["segments"].append(entry)
    info["probe_cache"]["size"] = len(_PROBE_CACHE)
    info["applied"] = True
    if len(seg_masks) == 1:
        return seg_masks[0], info
    fps_f = float(Fraction(str(fps))) if "/" in str(fps) else float(fps)
    total = int(math.ceil(float(duration) * fps_f)) + 5 + 30
    counts, prev = [], 0
    for i in range(len(bounds)):
        edge = (total if i == len(bounds) - 1
                else int(round((bounds[i + 1][0] - start0) * fps_f)))
        counts.append(edge - prev)
        prev = edge
    import hashlib
    key_src = "|".join(f"{m.name}:{c}" for m, c in zip(seg_masks, counts))
    key = hashlib.sha1(f"{key_src}|{fps}".encode()).hexdigest()[:16]
    dst = cache_dir() / _bounded_name(f"maskseg_{key}.mkv")
    if not dst.exists():
        args = ["ffmpeg", "-hide_banner", "-v", "error", "-y"]
        for mp in seg_masks:
            args += ["-loop", "1", "-framerate", str(fps), "-i", str(mp)]
        fc = "".join(
            f"[{i}:v]trim=end_frame={c},setpts=PTS-STARTPTS[v{i}];"
            for i, c in enumerate(counts))
        fc += ("".join(f"[v{i}]" for i in range(len(counts)))
               + f"concat=n={len(counts)}:v=1:a=0,format=gray[s]")
        args += ["-filter_complex", fc, "-map", "[s]",
                 "-c:v", "ffv1", str(dst)]
        subprocess.run(args, check=True)
        _prune_mask_cache()
    info["mask_frames"] = counts
    info["mask_track"] = dst.name
    return dst, info


def sphere_filtergraph(spec: StitchSpec, gain: tuple,
                       sphere_size=(2048, 1024), tone=None,
                       mask_override: Path | None = None) -> tuple[str, Path]:
    """Two-pass sphere assembly over BAKED lens tracks (see bake_lens_tracks:
    deflare + gain already applied). Inputs: [0:v] lens A equirect source,
    [1:v] lens B equirect source, [2:v] ramp mask. Each lens is projected
    with its own calibrated FOV; maskedmerge joins them on [s]. Fisheye
    mapping follows ffmpeg's v360 equidistant model (ih_fov/iv_fov set the
    input scale; https://ffmpeg.org/ffmpeg-filters.html, v360 section).
    tone: optional (posA, negA, posB, negB) looped-still Paths from
    tone_fields (static per-window edge/residual corrections). They ride as
    [3:v]..[6:v]; applied post-v360 pre-merge in GBRP (corrections are
    computed in BGR). Returns (filter snippet, mask path)."""
    w, h = sphere_size
    polys = None
    if getattr(spec, "seam", "meridian") == "routed" and spec.seam_path:
        polys = load_polylines(spec.seam_path)
    # mask_override: a per-segment cert-trimmed mask (PNG or mask track)
    # from segment_trim_masks; default builds the rim-trimmed routed mask.
    mask = mask_override or mask_path(
        spec.lens_fov_a, spec.ramp_deg, w, h, spec.lens_fov_b,
        polylines=polys,
        rim_trim_bin=getattr(spec, "rim_trim_bin", 92),
        roll_b_deg=getattr(spec, "roll_b_deg", 0.0),
        yaw_b_deg=getattr(spec, "yaw_b_deg", 0.0),
        seam_bias_deg=getattr(spec, "seam_bias_deg", 0.0))
    gb, gg, gr = gain
    roll_b = _roll_suffix(getattr(spec, "roll_b_deg", 0.0))
    yaw_b = _yaw_b_param(getattr(spec, "yaw_b_deg", 0.0))
    fg = (
        f"[0:v]v360=input=fisheye:output=e:ih_fov={spec.lens_fov_a}"
        f":iv_fov={spec.lens_fov_a}:w={w}:h={h},format=yuv444p[c];"
        f"[1:v]v360=input=fisheye:output=e:ih_fov={spec.lens_fov_b}"
        f":iv_fov={spec.lens_fov_b}:yaw={yaw_b:g}{roll_b}:w={w}:h={h},format=yuv444p[d];"
        f"[2:v]format=gbrp[e];[c][d][e]maskedmerge,format=yuv444p[s]")
    if tone is not None:
        # static tone corrections post-v360 (GBRP: corrections are BGR),
        # pre-merge: [3:v]..[6:v] = posA/negA/posB/negB looped stills
        fg = (
            f"[0:v]v360=input=fisheye:output=e:ih_fov={spec.lens_fov_a}"
            f":iv_fov={spec.lens_fov_a}:w={w}:h={h},format=gbrp[c0];"
            f"[3:v]format=gbrp[tAp];[c0][tAp]blend=all_mode=addition[c1];"
            f"[4:v]format=gbrp[tAn];[c1][tAn]blend=all_mode=subtract[c];"
            f"[1:v]v360=input=fisheye:output=e:ih_fov={spec.lens_fov_b}"
            f":iv_fov={spec.lens_fov_b}:yaw={yaw_b:g}{roll_b}:w={w}:h={h},format=gbrp[d0];"
            f"[5:v]format=gbrp[tBp];[d0][tBp]blend=all_mode=addition[d1];"
            f"[6:v]format=gbrp[tBn];[d1][tBn]blend=all_mode=subtract[d];"
            f"[2:v]format=gbrp[e];[c][d][e]maskedmerge,format=yuv444p[s]")
    return fg, mask
