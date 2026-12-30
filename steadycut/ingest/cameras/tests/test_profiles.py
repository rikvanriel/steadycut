"""Camera profile tests: a profile is model-wide facts, not measurements.

The axis map belongs to a camera BODY and lives in the user's registry, so the
model profile must not carry one -- an unmeasured body has to be measured, not
handed another camera's numbers.
"""
from steadycut.ingest.cameras.insta360_x4 import PROFILE as X4
from steadycut.ingest.cameras.profiles import MODEL_PROFILES, profile_for


def test_x4_profile_is_registered_without_a_measured_map() -> None:
    assert MODEL_PROFILES["Insta360 X4"] is X4
    # Measure-first: the map is per body and stored in the user's config, so
    # the model profile carries None and the registry attaches the measured
    # one. A non-None map here would be a silently shared X4 constant.
    assert X4.axis_map is None


def test_x4_geometry_carries_the_stitch_facts() -> None:
    lens = X4.lens
    assert lens.projection == "dfisheye" and lens.lenses == 2
    assert lens.stack_order == "rear_first"
    # Mean of the four makernotes estimates in the trailer.
    assert abs(lens.lens_fov_deg - 181.37) < 1e-9


def test_unknown_model_returns_none() -> None:
    assert profile_for("Camera That Does Not Exist") is None
    assert profile_for(None) is None


def test_x4_capabilities_and_framing_ceilings() -> None:
    assert "gyro_stabilize" in X4.capabilities
    assert X4.prestabilized_default is False
    assert X4.max_useful_hfov == {"4:3": 120.0, "9:16": 51.0}


def test_register_refuses_duplicates() -> None:
    import pytest
    from steadycut.ingest.cameras.profiles import CameraProfile, register
    with pytest.raises(ValueError):
        register(X4)  # already registered by the camera file's import


def test_x4_geometry_carries_the_nominal_per_lens_pair() -> None:
    lens = X4.lens
    # Per-lens means of the makernotes half-FOV estimates grouped per
    # lens (track order): A 2*mean(91.077, 91.065), B 2*mean(90.291,
    # 90.300). Model facts, never a fitted body value.
    assert lens.fov_pair() == (182.142, 180.591)
    # The legacy single-FOV mean stays the pair's mean (source
    # estimates rounded), so single-id_fov paths are unchanged.
    assert abs(sum(lens.fov_pair()) / 2 - lens.lens_fov_deg) < 0.01


def test_lens_geometry_fov_pair_falls_back_to_the_mean() -> None:
    from steadycut.ingest.cameras.profiles import LensGeometry
    g = LensGeometry(projection="dfisheye", lenses=2, lens_fov_deg=180.0,
                     stack_order="rear_first")
    assert g.fov_pair() == (180.0, 180.0)
    g2 = LensGeometry(projection="dfisheye", lenses=2, lens_fov_deg=180.0,
                      stack_order="rear_first", lens_fov_a_deg=190.0)
    assert g2.fov_pair() == (190.0, 180.0)
