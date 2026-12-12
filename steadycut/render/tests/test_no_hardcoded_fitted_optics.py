"""Grep-proof pin: no fitted body value or serial gate in production code.

Fitted optics are per-body registry data (registry.record_fitted_optics,
served generically by optics_select); renderer defaults resolve to the
model profile's nominal pair (sphere_maps.resolve_fov_pair). This test
scans every non-test .py file in the steadycut package for the fitted
literals, the fitted serial and the retired constant names: any return
of a hard-coded fitted value fails here. It fails on the pre-refactor
tree (185.6/197.5 defaults, FITTED_FOV_*/ROLL_B_*/YAW_B_* constants,
the serial-gated roll) and passes once they live only in test fixtures
and the user's cameras.json.
"""
import re
from pathlib import Path

BANNED = [
    r"\b185\.6\b",
    r"\b197\.5\b",
    r"IBMYA2410M3EB5",
    r"\bFITTED_FOV[A-Z_]*",
    r"\bROLL_B_(DEG|SERIAL)\b",
    r"\bYAW_B_(DEG|SERIAL)\b",
    r"\bX4_LENS_FOV_DEG\b",
    r"\b1\.34\b",
    r"\b0\.575\b",
]
_PATTERN = re.compile("|".join(f"(?:{p})" for p in BANNED))

# steadycut/render/tests/<this file> -> the steadycut package root.
_PACKAGE = Path(__file__).resolve().parents[2]


def test_no_fitted_literals_or_gates_in_production_code():
    hits = []
    for path in sorted(_PACKAGE.rglob("*.py")):
        if "tests" in path.parts:
            continue
        for lineno, line in enumerate(
                path.read_text(errors="ignore").splitlines(), 1):
            m = _PATTERN.search(line)
            if m:
                rel = path.relative_to(_PACKAGE.parent)
                hits.append(f"{rel}:{lineno}: {m.group(0)}")
    assert hits == [], (
        "fitted optics belong in the per-body registry, not in code:\n"
        + "\n".join(hits))
