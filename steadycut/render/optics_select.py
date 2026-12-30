"""Per-recording optics selection (Task 1.3): serial -> profile -> spec.

Scores stored profiles plus a fresh grid fit on textured frames; the winner
within tolerance serves. A fresh fit that lands on a stored candidate
CONFIRMS it (the second-recording rule, automatic); one that lands nowhere
enrolls a new namespaced candidate and serves per-file until confirmed.
"""
from __future__ import annotations

from steadycut.ingest.cameras.registry import (OPTICS_FOV_EPS,
                                                confirm_optics, optics_for,
                                                record_optics)
from steadycut.render.fov_fit import fit, render_pair, score_sphere

TOL_EDGE = 0.10  # winner must be within 10% edge-ratio of the fresh best


def _frames(source, times=(10.0, 30.0, 60.0)):
    import subprocess
    import tempfile
    cv2 = __import__("cv2")
    out = []
    with tempfile.TemporaryDirectory() as tmp:
        for t in times:
            pair = []
            for trk in (0, 1):
                p = f"{tmp}/L{trk}.png"
                subprocess.run(
                    f"ffmpeg -hide_banner -v error -ss {t} -i '{source}' "
                    f"-map 0:v:{trk} -frames:v 1 -y {p}",
                    shell=True, check=True, timeout=180)
                pair.append(cv2.imread(p))
            if pair[0] is not None and pair[1] is not None:
                out.append(tuple(pair))
    return out


def _score_profile(pairs, fa, fb):
    scores = [score_sphere(render_pair(A, B, fa, fb)) for A, B in pairs]
    return sum(s[0] for s in scores) / len(scores)


def derive_seam_bias(prof, ramp_deg=4.0):
    """Per-body seam bias (deg) derived from a served optics profile.

    Reads the profile's measured rim-fringe onsets
    (rim_onset_a_deg / rim_onset_b_deg) and served FOV pair and
    applies sphere_maps.derive_seam_bias_deg. A profile without
    onsets (fresh/default servings, bodies never rim-measured)
    derives 0.0 -- no code literal ever substitutes for a missing
    per-body measurement. A stored seam_bias_deg field, if a profile
    carries one, is not trusted: the derivation always recomputes
    from onsets, so the served bias is auditable from its inputs.
    """
    from steadycut.render.sphere_maps import derive_seam_bias_deg
    return derive_seam_bias_deg(prof.get("fov_a"), prof.get("fov_b"),
                                prof.get("rim_onset_a_deg"),
                                prof.get("rim_onset_b_deg"),
                                ramp_deg=ramp_deg)


def select_optics(source, serial, fw, serial_known):
    """Returns (profile_dict, fresh_fit_bool). profile_dict carries fov_a,
    fov_b, deflare_poly, gain_default, id (or None when refused), and
    fov_source: where the served pair came from -- "stored-fitted" (the
    body's own fitted profile), "stored", "fresh", or "model-fallback"
    (the model profile's nominal per-lens pair). The certs add "spec"
    for an explicit StitchSpec pair certed without a fov_source.

    Fitted-profile rule (generic, data-driven): a stored profile carrying
    the fitted marker (registry.record_fitted_optics: "fitted": True,
    with its fitted FOV pair / roll / yaw / rim onsets) is served
    directly for its body, ahead of any scoring, provided it passes the
    full-globe guard. No serial is named in code: the marker in the
    body's own registry entry is the gate, so any body fitted the same
    way serves the same way, and a body with no fitted entry falls
    through to the scoring contest below. When several fitted entries
    are stored and not superseded, the most recently recorded one serves
    (fitted[-1]): record_fitted_optics appends fitted-2 for a different
    pair and moves a same-pair re-recorded entry to the end, marking
    only the profiles its caller names in supersedes as superseded, so
    serving fitted[0] would keep a stale fitted-1 ahead of an
    un-superseded fitted-2. Every other stored profile for the body
    rides along as superseded_optics (all stored ids except the served
    entry's -- the list records what did not serve, not that the fitted
    entry superseded them in the registry) with a WARNING naming them; a
    deflare_poly / gain_default the fitted entry lacks carries over
    from the first superseded profile that has it. The short-circuit
    also skips frame extraction and the fresh grid fit: re-measuring a
    body whose pair is already fitted would only risk enrolling a worse
    candidate beside it.

    Fitted profiles surface through optics_for, so they are
    firmware-gated like every stored profile: a body whose firmware
    changed past the fitted entry's is re-fit on the scoring path
    rather than served a stale fit, and its rim onsets (carried on
    every stored profile) only derive a seam bias there.

    Full-globe guard: stabilization sweeps the view window anywhere, so a
    profile whose FOVs sum below 360 deg (true coverage holes) is never
    served — stored holes are skipped, a fresh hole falls back to the
    model nominal pair. Narrow joints (< 4 deg ramp) serve but cert-flag
    narrow_joint (blend ramp eats past coverage: cut + smear, eye-rejected
    on fb177)."""
    from steadycut.render.sphere_maps import full_globe_ok, resolve_fov_pair
    if serial_known:
        stored_all = optics_for(serial, fw)
        fitted = [q for q in stored_all
                  if q.get("fitted") and q.get("status") != "superseded"
                  and "fov_a" in q and "fov_b" in q
                  and full_globe_ok(q["fov_a"], q["fov_b"])[0]]
        if fitted:
            # Most recently recorded fitted entry serves (see docstring).
            win = dict(fitted[-1])
            superseded = [q.get("id") for q in stored_all
                          if q.get("id") and q.get("id") != win.get("id")]
            for q in stored_all:
                if q.get("id") == win.get("id"):
                    continue
                for k in ("deflare_poly", "gain_default"):
                    if k not in win and k in q:
                        win[k] = q[k]
            win["fov_source"] = "stored-fitted"
            win["superseded_optics"] = superseded
            if superseded:
                print(f"CLI| WARNING optics {superseded} not served; "
                      f"the fitted profile {win.get('id')} "
                      f"({win['fov_a']:g}/{win['fov_b']:g}) serves for serial "
                      f"{serial}; stored profiles left on disk untouched")
            return win, False
    pairs = _frames(source)
    if not pairs:
        fa, fb = resolve_fov_pair()
        return {"id": None, "fov_a": fa, "fov_b": fb,
                "fov_source": "model-fallback"}, True
    stored = (optics_for(serial, fw) if serial_known else [])
    fresh = fit(*pairs[0])
    ffa, ffb, _, _ = fresh
    fresh_ok, fresh_joint = full_globe_ok(ffa, ffb)
    scored = [(p, _score_profile(pairs, p["fov_a"], p["fov_b"]))
              for p in stored
              if "fov_a" in p and "fov_b" in p
              and p.get("status") != "superseded"
              and full_globe_ok(p["fov_a"], p["fov_b"])[0]]
    scored.sort(key=lambda r: r[1])
    fresh_score = _score_profile(pairs, ffa, ffb)
    if scored and scored[0][1] <= fresh_score * (1 + TOL_EDGE):
        win = dict(scored[0][0])
        if win.get("status") == "candidate" and serial_known:
            # Serving a candidate on a second recording IS the confirmation.
            confirm_optics(serial, win["id"], str(source))
            win["status"] = "confirmed"
        if full_globe_ok(win["fov_a"], win["fov_b"])[1] < 4.0:
            win["narrow_joint"] = True
        win["fov_source"] = "stored"
        return win, False
    if not fresh_ok:
        # The fresh fit opened coverage holes: serve the model nominal
        # pair (full globe), never the hole. Selection stays refused.
        fa, fb = resolve_fov_pair()
        return {"id": None, "fov_a": fa, "fov_b": fb,
                "fov_source": "model-fallback"}, True
    if not serial_known:
        return {"id": None, "fov_a": ffa, "fov_b": ffb,
                "fov_source": "fresh"}, True
    # fresh fit: confirm a nearby candidate or enroll a new one.
    for p in stored:
        try:
            if (abs(float(p["fov_a"]) - ffa) <= OPTICS_FOV_EPS
                    and abs(float(p["fov_b"]) - ffb) <= OPTICS_FOV_EPS):
                confirm_optics(serial, p["id"], str(source))
                return dict(p, id=p["id"], fov_source="stored"), True
        except (KeyError, TypeError, ValueError):
            continue
    entry = record_optics(serial, {"fov_a": ffa, "fov_b": ffb,
                                   "fw": fw}, serial_known=True)
    new = entry["optics"][-1]
    return dict(new, fov_source="fresh"), True
