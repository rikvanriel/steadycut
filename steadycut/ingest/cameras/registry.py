"""Camera registry: measured per-body data, stored OUTSIDE the source tree.

Every .insv trailer carries Metadata with serial_number, camera_type,
fw_version and a per-unit calibration block ("offset"). Measured constants
that belong to one camera body -- at minimum the gyro axis map, which is what
turns a recording into a usable stabilisation -- are kept in the user's config
file (see store.py), keyed by serial number. They are NOT in the source:
an rpm/deb install ships a read-only tree, and a value discovered on first use
has to outlive a package upgrade.

Nothing here guesses. A body with no stored measurement returns
status "needs_measure", and the CLI measures it from the user's own footage
(steadycut.calibration.discover) and stores the result -- so first use of a
new camera is automatic rather than a request to run scripts.
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from steadycut.ingest.cameras import store


def axis_map_for(key: str, fw: str | None = None):
    """The stored axis map for a body, or None when it must be (re)measured.

    Keyed by serial number, so every file from one body reuses the single
    measurement taken for it -- there is no per-file re-measurement, and no
    per-file copy of the same numbers.

    A stored measurement records the firmware it was taken under. A firmware
    update can change the gyro's axis order or sign convention (and the
    trailer's per-unit calibration), so a map measured under a different
    firmware is treated as absent and the body is re-measured once. That costs
    one short window and buys the difference between a correct correction and
    a silently inverted one.
    """
    from steadycut.ingest.cameras.profiles import AxisMap

    data = store.entry(key) or {}
    raw = data.get("axis_map")
    if not raw:
        return None
    stored_fw = data.get("fw")
    if fw is not None and stored_fw and stored_fw != fw:
        return None
    try:
        return AxisMap(
            yaw=tuple(raw["yaw"]), pitch=tuple(raw["pitch"]),
            roll=tuple(raw["roll"]))
    except (KeyError, TypeError, ValueError):
        return None


def stale_reason(key: str, fw: str | None) -> str | None:
    """Why a stored measurement cannot be reused, when that is the reason."""
    data = store.entry(key) or {}
    stored_fw = data.get("fw")
    if data.get("axis_map") and fw and stored_fw and stored_fw != fw:
        return (f"firmware changed from {stored_fw} to {fw}: the gyro axis "
                "convention may have moved, so the axes are re-measured once")
    return None


def describe(serial: str) -> dict:
    """A camera's entry from the user's registry, or a measure-first stub.

    Usable means the stored map parses: a truncated or hand-edited entry is
    reported as not usable rather than trusted because it looks present.
    """
    data = store.entry(serial)
    optics = optics_for(serial, data.get("fw") if data else None) if data else []
    extra = {}
    if optics:
        extra["optics"] = [p.get("id", "?") for p in optics]
    if data and axis_map_for(serial) is not None:
        return {"serial": serial, "known": True, **data, **extra}
    if data:
        return {"serial": serial, "known": False, **data,
                "action": ("this body is registered but has no usable axis map "
                           "yet; it is measured automatically on first use")}
    return {"serial": serial, "known": False,
            "action": ("not measured yet; the stabiliser measures this body "
                       "from its own footage on first use and stores it in "
                       f"{store.registry_path()}")}


def record_measured(key: str, *, model: str | None = None,
                    fw: str | None = None, axis_map: dict | None = None,
                    measured: dict | None = None, note: str | None = None
                    ) -> dict:
    """Store a measurement (or the fact that one is missing) for a body.

    `key` is the trailer serial number, or the model name for files that carry
    no trailer. Only non-None fields are written, so a later measurement can
    add detail without clearing what is already known.
    """
    fields = {}
    if model is not None:
        fields["model"] = model
    if fw is not None:
        fields["fw"] = fw
    if axis_map is not None:
        fields["axis_map"] = axis_map
    if measured is not None:
        fields["measured"] = measured
    if note is not None:
        fields["note"] = note
    return store.upsert(key, fields)


OPTICS_FOV_EPS = 0.25  # dedup: fits closer than this are the same cover


def _optics_usable_key(key: str) -> bool:
    """Optics are strictly per-body. The file cache defaults a missing serial
    to the literal "missing" and record_measured falls back to model names;
    both would share one optics profile across bodies, i.e. a guess."""
    return bool(key) and key != "missing" and not key.startswith("model:")


def optics_for(key: str, fw: str | None = None) -> list:
    """Stored optics profiles for a body, or [] when none may be reused.

    [] covers: never registered, legacy entry without optics, refused key,
    and firmware mismatch (same rule as the axis map — optics measured under
    a different firmware are treated as absent). Never a guessed default.
    """
    if not _optics_usable_key(key):
        return []
    data = store.entry(key) or {}
    profiles = data.get("optics") or []
    if not isinstance(profiles, list):
        return []
    out = []
    for p in profiles:
        if not isinstance(p, dict):
            continue
        stored_fw = p.get("fw")
        if fw is not None and stored_fw and stored_fw != fw:
            continue
        out.append(p)
    return out


def record_optics(key: str, profile: dict, *, serial_known: bool) -> dict:
    """Store an optics profile, deduplicated, under one lock hold.

    `serial_known` must be True — the caller asserts the key is a trailer
    serial, not a model fallback or a cache miss. Model-keyed bodies refuse
    optics outright (ValueError: share nothing across bodies). Near-duplicate
    FOVs (within OPTICS_FOV_EPS) return the existing profile instead of
    appending. Candidate IDs are per-body namespaced ({key}-cand-N).
    """
    if not serial_known or not _optics_usable_key(key):
        raise ValueError(
            f"refusing optics for key {key!r}: optics are per-body, keyed by "
            "trailer serial; model fallbacks and missing serials share "
            "profiles across bodies")

    def _add(item):
        profiles = [p for p in (item.get("optics") or [])
                    if isinstance(p, dict)]
        fa, fb = profile.get("fov_a"), profile.get("fov_b")
        for p in profiles:
            try:
                if (abs(float(p["fov_a"]) - float(fa)) <= OPTICS_FOV_EPS
                        and abs(float(p["fov_b"]) - float(fb)) <= OPTICS_FOV_EPS):
                    return item  # same cover, already stored
            except (KeyError, TypeError, ValueError):
                continue
        n = sum(1 for p in profiles
                if str(p.get("id", "")).startswith(f"{key}-cand-")) + 1
        rec = {"id": f"{key}-cand-{n}", "status": "candidate",
               **{k: v for k, v in profile.items() if k != "id"}}
        profiles.append(rec)
        item["optics"] = profiles
        return item

    return store.update(key, _add)


def record_fitted_optics(key: str, profile: dict, *, serial_known: bool = True,
                         supersedes=()) -> dict:
    """Store a body's FITTED optics profile: measured serving values that
    are served directly, without a fresh-fit contest, for this body only.

    A fitted profile carries the per-body serving facts a grid fit cannot
    recover (the FOV pair a dose scan nulled, the fitted B-lens roll/yaw
    deltas, measured rim onsets) under the marker `"fitted": True`.
    Selection (optics_select) keys on that marker generically -- no serial
    is ever named in code. IDs are per-body ({key}-fitted-N); re-recording
    the same FOV pair updates the existing fitted entry in place instead
    of appending a duplicate, and moves it to the end of the list, so
    fitted[-1] is the most recently recorded fitted entry. Profiles named
    in `supersedes` are marked status "superseded" (kept on disk, never
    served over the fitted entry) and the fitted entry records them in
    its own `supersedes` field.

    Same per-body guard as record_optics: model fallbacks and missing
    serials refuse outright -- optics are never shared across bodies.
    """
    if not serial_known or not _optics_usable_key(key):
        raise ValueError(
            f"refusing fitted optics for key {key!r}: optics are per-body, "
            "keyed by trailer serial; model fallbacks and missing serials "
            "share profiles across bodies")

    def _add(item):
        profiles = [p for p in (item.get("optics") or [])
                    if isinstance(p, dict)]
        rec_fields = {k: v for k, v in profile.items()
                      if k not in ("id", "fitted")}
        rec_fields["fitted"] = True
        if supersedes:
            rec_fields["supersedes"] = list(supersedes)
        fa, fb = rec_fields.get("fov_a"), rec_fields.get("fov_b")
        target = None
        for p in profiles:
            if not p.get("fitted"):
                continue
            try:
                if (abs(float(p["fov_a"]) - float(fa)) <= OPTICS_FOV_EPS
                        and abs(float(p["fov_b"]) - float(fb)) <= OPTICS_FOV_EPS):
                    target = p
                    break
            except (KeyError, TypeError, ValueError):
                continue
        if target is None:
            n = sum(1 for p in profiles
                    if str(p.get("id", "")).startswith(f"{key}-fitted-")) + 1
            target = {"id": f"{key}-fitted-{n}",
                      "status": rec_fields.pop("status", "confirmed"),
                      **rec_fields}
            profiles.append(target)
        else:
            target.update(rec_fields)
            # Most recently recorded fitted entry serves (fitted[-1]):
            # a same-pair re-fit must outrank a different-pair entry
            # recorded after it (A-B-A), not keep its old position.
            profiles.remove(target)
            profiles.append(target)
        for sid in supersedes:
            for p in profiles:
                if p is not target and p.get("id") == sid:
                    p["status"] = "superseded"
        item["optics"] = profiles
        return item

    return store.update(key, _add)


def record_rim_onsets(key: str, onset_a_deg, onset_b_deg, *,
                      serial_known: bool = True, note: str | None = None) -> dict:
    """Store a body's measured rim-fringe onsets on its optics profiles.

    Onsets are per-lens measured properties of the body (delivered
    incidence where rim colour fringe starts, e.g. rim blue excess
    past a threshold), independent of any candidate FOV pair, so
    they are written onto every stored optics profile for the body
    and ride the fitted-profile selection in optics_select.
    Goes through store.update (registry lock, atomic write); a body
    with no stored optics profile gets none here -- onsets land
    when a profile is enrolled, and a profile without onsets simply
    derives seam bias 0 downstream.
    """
    if not serial_known or not _optics_usable_key(key):
        raise ValueError(
            f"refusing rim onsets for key {key!r}: onsets are per-body, "
            "keyed by trailer serial")

    def _add(item):
        profiles = [p for p in (item.get("optics") or [])
                    if isinstance(p, dict)]
        for p in profiles:
            p["rim_onset_a_deg"] = float(onset_a_deg)
            p["rim_onset_b_deg"] = float(onset_b_deg)
            if note is not None:
                p["rim_onset_note"] = note
        item["optics"] = profiles
        return item

    return store.update(key, _add)


def confirm_optics(key: str, profile_id: str, source: str) -> dict:
    """Promote a candidate after a second recording fits within tolerance.

    The caller decides the tolerance (the fit margin lives with the fit);
    this only flips the status and records the confirming file.
    """
    def _confirm(item):
        for p in (item.get("optics") or []):
            if isinstance(p, dict) and p.get("id") == profile_id:
                p["status"] = "confirmed"
                p.setdefault("confirmed_by", []).append(source)
        return item

    return store.update(key, _confirm)


def _cache_key(path) -> str:
    from pathlib import Path as P
    st = P(path).stat()
    return f"{P(path).resolve()}|{st.st_size}|{int(st.st_mtime)}"


def file_camera(path, reseed: bool = False) -> dict:
    """Identify the camera that recorded a file, from its trailer.

    The full .telemetry() dump materializes ~2M per-sample dicts and gets
    OOM-killed on a loaded box, so identity metadata is cached per
    (path, size, mtime) after the first successful parse. Pass reseed=True
    (or delete the cache file) to force a fresh parse.
    """
    # Before the identity cache as well as before the parser, as in
    # telemetry.load(): identity parsed under an unsupported version
    # must not slip through on a cache hit either.
    from steadycut.ingest.telemetry import check_telemetry_parser_version
    check_telemetry_parser_version()
    key = _cache_key(path)
    if not reseed:
        hit = store.load_file_cache().get(key)
        if hit:
            entry = describe(hit.get("serial_number", "missing"))
            entry.update({k: hit.get(k) for k in ("model", "fw")})
            entry["offset_len"] = hit.get("offset_len", 0)
            entry["cached"] = True
            return entry
    import telemetry_parser
    md = telemetry_parser.Parser(str(path)).telemetry()[0]["Default"]["Metadata"]
    meta = {"serial_number": md.get("serial_number", "missing"),
            "model": md.get("camera_type"), "fw": md.get("fw_version"),
            "offset_len": len(md.get("offset") or [])}
    store.store_file_cache(key, meta)
    entry = describe(meta["serial_number"])
    entry.update({k: meta[k] for k in ("model", "fw")})
    entry["offset_len"] = meta["offset_len"]
    entry["cached"] = False
    return entry


if __name__ == "__main__":
    import json
    import sys
    try:
        print(json.dumps(file_camera(sys.argv[1]), indent=1))
    except Exception as exc:  # renders carry no trailer: not a camera file
        print(json.dumps({"file": sys.argv[1], "known": False,
                          "reason": f"no camera trailer ({exc})"}))


# --- identification: trailer first, then container sniffing, then a hint ---

def _probe_streams(path) -> dict:
    """ffprobe the container (streams + format tags), {} on any failure."""
    import json
    import subprocess
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-print_format", "json",
             "-show_format", "-show_streams", str(path)],
            capture_output=True, text=True, check=True,
            timeout=30.0).stdout
        return json.loads(out)
    except Exception:
        return {}


def _has_gpmf(probe: dict) -> bool:
    """A GoPro GPMF telemetry track: data stream named gpmd."""
    for stream in probe.get("streams", []):
        if (stream.get("codec_name") == "gpmd"
                or "gpmd" in str(stream.get("codec_tag_string", ""))):
            return True
    return False


def _is_dji(probe: dict) -> bool:
    """DJI metadata in the container tags."""
    tags = (probe.get("format", {}) or {}).get("tags", {}) or {}
    return any("dji" in str(value).lower() for value in tags.values())


def _measured(source, key, profile, via, serial, model, fw=None) -> dict:
    """Attach the stored axis map to a profile, or ask for a measurement.

    Returns either a usable identification (status "ok", profile carrying the
    measured axis map) or status "needs_measure", which the CLI turns into an
    automatic measurement on the user's own footage.
    """
    am = axis_map_for(key, fw)
    base = {"via": via, "serial": serial, "model": model,
            "measure_key": key, "source": str(source), "file_model": model,
            "fw": fw}
    if am is not None:
        return {"status": "ok", "profile": replace(profile, axis_map=am), **base}
    return {**base, "status": "needs_measure", "profile": profile,
            "reason": stale_reason(key, fw) or (
                f"{model} has no measured axis map for this body ({key})"),
            "action": ("the axis map is measured automatically from this "
                       "file's own gyro and image motion, then stored in "
                       f"{store.registry_path()}")}


def identify(path, hint: str | None = None, reseed: bool = False) -> dict:
    """Identify the camera behind a file, and its profile.

    Order: camera trailer (serial-keyed, cached identity parse), then
    container sniffing (GPMF, DJI), then an explicit --camera hint. Refuses
    with format-aware instructions at every dead end -- never guesses a
    profile. Statuses: "ok" carries a usable profile (measured axis map
    attached); "needs_measure" carries everything needed to measure one;
    "refused" carries the next step.
    """
    from steadycut.ingest.cameras.profiles import profile_for
    from steadycut.ingest.telemetry import (
        UnsupportedTelemetryParserVersionError,
    )

    # 1. camera trailer (Insta360 family; cached identity parse).
    try:
        cam = file_camera(path, reseed=reseed)
    except UnsupportedTelemetryParserVersionError:
        raise  # not a missing trailer: container sniffing must not mask it
    except Exception:
        cam = None
    if cam is not None:
        serial = cam.get("serial")
        model = cam.get("model")
        profile = profile_for(model)
        if profile is None:
            return {"status": "refused", "via": "trailer", "serial": serial,
                    "model": model, "profile": None,
                    "reason": (f"{model} ({serial}) is identified but has no "
                               "camera profile"),
                    "action": ("this model is not supported yet: add its "
                               "model-wide profile (lens geometry, stack "
                               "order, capabilities) under "
                               "steadycut/ingest/cameras/")}
        return _measured(path, serial or model, profile, "trailer", serial,
                         model, cam.get("fw"))

    # 2. container sniffing for known-but-unsupported families.
    probe = _probe_streams(path)
    if _has_gpmf(probe):
        return {"status": "refused", "via": "gpmf", "serial": None,
                "model": None, "profile": None,
                "reason": "GoPro GPMF telemetry detected, no loader yet",
                "action": "the GPMF loader lands at plan milestone D; until "
                          "then this file is out of scope"}
    if _is_dji(probe):
        return {"status": "refused", "via": "dji", "serial": None,
                "model": None, "profile": None,
                "reason": "DJI metadata detected, no loader yet",
                "action": "the DJI loader lands at plan milestone D; until "
                          "then this file is out of scope"}

    # 3. explicit hint: no serial to key the measurement by, so the model
    #    name is the key.
    if hint:
        profile = profile_for(hint)
        if profile is not None:
            return _measured(path, hint, profile, "hint", None, hint)
        return {"status": "refused", "via": "hint", "serial": None,
                "model": hint, "profile": None,
                "reason": f"no camera profile for --camera {hint}",
                "action": "profiles live in steadycut/ingest/cameras/"}

    return {"status": "refused", "via": None, "serial": None, "model": None,
            "profile": None,
            "reason": (f"{Path(path).name}: no camera trailer and no known "
                       "container signature"),
            "action": ("pass --camera MODEL if you know the body; otherwise "
                       "this format is unsupported")}
