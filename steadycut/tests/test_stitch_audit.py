"""Pins for the explicit-legacy audit completion.

The contract under test is source-level by design: every measurement
render must name its stitch explicitly (method="legacy", directly or via
a module constant assigned exactly that), and every deliberate
follow-the-default render must name none -- inheriting blend is the
decision, declared in a comment at the site. Rendering each instrument
would need footage; what must never regress silently is the choice
itself, which is exactly what an AST walk can see.
"""
import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "steadycut"

# Measurement instruments: many renders and/or a metric that cannot see
# the seam, baselined under legacy (blend FOVs 195.9/197.5 change the
# pixel-motion scale). Files -> functions whose render() calls pin.
PINNED = {
    "harness/evaluate.py": None,          # every render() in the file
    "calibration/calibrate.py": {"measure"},
    "calibration/discover.py": {"probe_frames"},
    "calibration/calibrate_transfer.py": {"still"},
    "framing/gaze.py": {"sweep"},
    "framing/visual_vertical.py": {"frame_at"},
    "framing/worldlock.py": {"main"},
}

# Delivered / human-viewed renders: deliberately inherit blend.
FOLLOW_DEFAULT = {
    "framing/keyframe_fov.py": {"main"},
    "stabilization/path.py": {"stabilise"},
    "render/reframe.py": {"_main"},
}


def _tree(rel):
    return ast.parse((ROOT / rel).read_text())


def _legacy_names(tree):
    """Names assigned StitchSpec(method="legacy") anywhere in the file."""
    out = set()
    for node in ast.walk(tree):
        targets, value = [], None
        if isinstance(node, ast.Assign):
            targets, value = node.targets, node.value
        elif isinstance(node, ast.AnnAssign):
            targets, value = [node.target], node.value
        if not (isinstance(value, ast.Call)
                and isinstance(value.func, ast.Name)
                and value.func.id == "StitchSpec"):
            continue
        for kw in value.keywords:
            if (kw.arg == "method" and isinstance(kw.value, ast.Constant)
                    and kw.value.value == "legacy"):
                for t in targets:
                    if isinstance(t, ast.Name):
                        out.add(t.id)
    return out


def _is_legacy_stitch(node, legacy_names):
    if isinstance(node, ast.Name):
        return node.id in legacy_names
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) \
            and node.func.id == "StitchSpec":
        return any(kw.arg == "method"
                   and isinstance(kw.value, ast.Constant)
                   and kw.value.value == "legacy"
                   for kw in node.keywords)
    return False


def _render_calls(tree, functions):
    """render(...) calls inside `functions` (None = whole file)."""
    scopes = [tree] if functions is None else [
        n for n in ast.walk(tree)
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
        and n.name in functions]
    assert scopes, "no matching function scope found"
    calls = []
    for scope in scopes:
        for node in ast.walk(scope):
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                    and node.func.id == "render"):
                calls.append(node)
    return calls


def test_measurement_sites_pin_legacy_explicitly():
    for rel, funcs in PINNED.items():
        tree = _tree(rel)
        legacy = _legacy_names(tree)
        calls = _render_calls(tree, funcs)
        assert calls, f"{rel}: no render() calls found to pin"
        for call in calls:
            stitch = next((kw.value for kw in call.keywords
                           if kw.arg == "stitch"), None)
            assert stitch is not None and _is_legacy_stitch(stitch, legacy), (
                f"{rel}:{call.lineno}: render must pin "
                f'StitchSpec(method="legacy") explicitly')


def test_delivered_sites_follow_blend_default_deliberately():
    for rel, funcs in FOLLOW_DEFAULT.items():
        calls = _render_calls(_tree(rel), funcs)
        assert calls, f"{rel}: no render() calls found"
        for call in calls:
            assert all(kw.arg != "stitch" for kw in call.keywords), (
                f"{rel}:{call.lineno}: deliberate follow-default site "
                "must not pass a stitch (blend by default)")


def test_no_other_render_site_is_left_undecided():
    """Any render() outside the two lists must still be accounted for.

    Known decided sites outside the lists above (delivered pipelines and
    already-pinned callers); a new render site fails here until someone
    declares which side of the audit it is on.
    """
    accounted = set(PINNED) | set(FOLLOW_DEFAULT) | {
        "core/pipeline.py",        # spec.stitch passthrough; measure_sync pins
        "framing/ladder.py",       # pins legacy (pitch sweep)
        "job.py",                  # pins legacy (proxy segments)
        "render/reframe.py",       # render() itself falls back to StitchSpec()
        "testing/synthetic_profile.py",  # ClipSpec only, no render call
    }
    for path in sorted(ROOT.rglob("*.py")):
        rel = str(path.relative_to(ROOT))
        if rel in accounted or "/tests/" in f"/{rel}" or rel.startswith("tests/"):
            continue
        for call in _render_calls(_tree(rel), None):
            stitch = next((kw.value for kw in call.keywords
                           if kw.arg == "stitch"), None)
            assert stitch is not None, (
                f"{rel}:{call.lineno}: undecided render site -- pin "
                'method="legacy" or declare deliberate follow-default')
