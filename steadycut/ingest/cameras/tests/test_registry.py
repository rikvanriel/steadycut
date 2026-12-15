"""Camera registry: measured data comes from the user's config, never the code.

A body is usable only once its axis map has been measured and stored; a body
with no stored map is reported as needing a measurement rather than silently
inheriting another camera's numbers.
"""
import json

import pytest

from steadycut.ingest.cameras import registry as R
from steadycut.ingest.cameras import store
from steadycut.ingest.cameras.profiles import AxisMap
from steadycut.ingest.telemetry import UnsupportedTelemetryParserVersionError

X4_AXIS = {"yaw": [1, -1], "pitch": [2, -1], "roll": [0, -1]}


@pytest.fixture
def cfg(monkeypatch, tmp_path):
    """Point the user's config and cache directories at a temp dir."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    return tmp_path


def test_unmeasured_body_is_unknown_and_says_where_to_look(cfg) -> None:
    entry = R.describe("NEVER-SEEN-0000")
    assert entry["known"] is False
    assert "cameras.json" in entry["action"]


def test_measured_body_resolves_and_its_map_parses(cfg) -> None:
    R.record_measured("S1", model="Insta360 X4", fw="v1", axis_map=X4_AXIS)
    entry = R.describe("S1")
    assert entry["known"] is True and entry["model"] == "Insta360 X4"
    assert R.axis_map_for("S1") == AxisMap(yaw=(1, -1), pitch=(2, -1),
                                          roll=(0, -1))


def test_registered_body_without_a_map_is_not_usable(cfg) -> None:
    R.record_measured("S2", model="Insta360 X4")
    entry = R.describe("S2")
    assert entry["known"] is False
    assert "axis map" in entry["action"]


def test_measurements_land_in_the_config_file(cfg) -> None:
    R.record_measured("S3", axis_map=X4_AXIS)
    assert store.registry_path().exists()
    assert "S3" in json.loads(store.registry_path().read_text())


def test_corrupt_stored_map_is_treated_as_unmeasured(cfg) -> None:
    store.upsert("S4", {"axis_map": {"yaw": [1, -1]}})  # pitch/roll missing
    assert R.axis_map_for("S4") is None
    assert R.describe("S4")["known"] is False


def test_file_camera_uses_the_cache_without_a_live_parse(cfg) -> None:
    # A cache hit must never touch telemetry_parser (the live call is the
    # OOM-killed one): seed the cache and the measurement, then identify.
    f = cfg / "clip.insv"
    f.write_bytes(b"\x00" * 1024)
    key = f"{f.resolve()}|1024|{int(f.stat().st_mtime)}"
    R.record_measured("IBMYA2410M3EB5", model="Insta360 X4",
                      axis_map=X4_AXIS)
    store.store_file_cache(key, {"serial_number": "IBMYA2410M3EB5",
                                 "model": "Insta360 X4", "fw": "v9",
                                 "offset_len": 16})
    got = R.file_camera(f)
    assert got["serial"] == "IBMYA2410M3EB5" and got["cached"] is True
    assert got["known"] is True


def _patch_parser_version(monkeypatch, version: str) -> None:
    monkeypatch.setattr(
        "steadycut.ingest.telemetry._installed_telemetry_parser_version",
        lambda: version)


def test_file_camera_refuses_unsupported_parser(cfg, monkeypatch) -> None:
    f = cfg / "clip.insv"
    f.write_bytes(b"\x00" * 1024)
    _patch_parser_version(monkeypatch, "0.4.0")
    with pytest.raises(UnsupportedTelemetryParserVersionError,
                       match=r"0\.4\.0"):
        R.file_camera(f)


def test_file_camera_refuses_unsupported_parser_even_on_cache_hit(
        cfg, monkeypatch) -> None:
    f = cfg / "clip.insv"
    f.write_bytes(b"\x00" * 1024)
    key = f"{f.resolve()}|1024|{int(f.stat().st_mtime)}"
    store.store_file_cache(key, {"serial_number": "IBMYA2410M3EB5",
                                 "model": "Insta360 X4", "fw": "v9",
                                 "offset_len": 16})
    _patch_parser_version(monkeypatch, "0.4.0")
    with pytest.raises(UnsupportedTelemetryParserVersionError,
                       match=r"0\.4\.0"):
        R.file_camera(f)


def test_identify_propagates_unsupported_parser_refusal(
        cfg, monkeypatch) -> None:
    """An unsupported parser is not a missing trailer: identify must
    not swallow it and fall through to container sniffing."""
    f = cfg / "clip.insv"
    f.write_bytes(b"\x00" * 1024)
    _patch_parser_version(monkeypatch, "0.4.0")
    with pytest.raises(UnsupportedTelemetryParserVersionError,
                       match=r"0\.4\.0"):
        R.identify(f)


def test_record_fitted_optics_marks_and_supersedes(cfg) -> None:
    R.record_measured("SYNREG1", model="Insta360 X4", fw="v1")
    entry = R.record_optics(
        "SYNREG1", {"fov_a": 184.0, "fov_b": 186.5, "fw": "v1"},
        serial_known=True)
    cand_id = entry["optics"][-1]["id"]
    out = R.record_fitted_optics(
        "SYNREG1",
        {"fov_a": 190.0, "fov_b": 194.0, "fw": "v1",
         "status": "confirmed", "roll_b_deg": 2.1},
        supersedes=[cand_id])
    fitted = out["optics"][-1]
    assert fitted["fitted"] is True
    assert fitted["id"] == "SYNREG1-fitted-1"
    assert fitted["supersedes"] == [cand_id]
    by_id = {p["id"]: p for p in out["optics"]}
    assert by_id[cand_id]["status"] == "superseded"


def test_record_fitted_optics_same_pair_updates_in_place(cfg) -> None:
    R.record_measured("SYNREG2", model="Insta360 X4", fw="v1")
    R.record_fitted_optics("SYNREG2",
                           {"fov_a": 190.0, "fov_b": 194.0, "fw": "v1"})
    out = R.record_fitted_optics(
        "SYNREG2",
        {"fov_a": 190.0, "fov_b": 194.0, "fw": "v1", "yaw_b_deg": 0.7})
    fitted = [p for p in out["optics"] if p.get("fitted")]
    assert len(fitted) == 1
    assert fitted[0]["id"] == "SYNREG2-fitted-1"
    assert fitted[0]["yaw_b_deg"] == 0.7


def test_record_fitted_optics_refuses_model_fallback(cfg) -> None:
    # Optics are per-body: a model fallback key must never carry a
    # fitted profile other bodies would then be served.
    with pytest.raises(ValueError):
        R.record_fitted_optics("model:Insta360 X4",
                               {"fov_a": 190.0, "fov_b": 194.0},
                               serial_known=False)
