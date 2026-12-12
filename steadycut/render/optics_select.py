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
    fov_source: where the served pair came from -- "fitted-pair" (the
    per-body plateau-null fit), "stored", "fresh", or "default".

    Fitted-pair rule: for FITTED_FOV_SERIAL the plateau-null pair is
    served directly, mirroring the ROLL_B_DEG serial gate in the CLI.
    A stored profile for that body (e.g. the superseded 184/186.5
    profile never overrides it, is never confirmed or enrolled over,
    and is left untouched on disk; its ids ride along as
    superseded_optics and a WARNING names them. Non-FOV stored fields
    carry over through a whitelist (deflare_poly, gain_default,
    roll_b_deg, yaw_b_deg, rim_onset_a_deg, rim_onset_b_deg from the
    first stored profile only -- stored[0]: record_rim_onsets
    writes every stored profile for the body, so [0] carries the
    current onset measurement; a later profile's onsets never
    silently replace it in this serving): anything else a
    stored profile carries -- fw, status,
    confirmation, or FOV-derived keys such as narrow_joint or a
    score -- does not leak into this serving. The yaw_b_deg entry
    is a dead carry: the prof.update below overwrites yaw_b_deg
    unconditionally with the fitted value, so a stored yaw never
    survives for this serial. The rim onsets have no such overwrite:
    they are per-body measurements the seam-bias derivation reads
    (see derive_seam_bias) -- carried through, never replaced by a
    code literal. Stored roll_b_deg has no such
    overwrite and would win, so a stored roll would pair with the
    yaw fitted at roll=1.34; that asymmetry is latent only, as no
    stored profile carries either field today. The short-circuit
    also skips frame extraction and the
    fresh grid fit: re-measuring a body whose pair is already fitted
    would only risk enrolling a worse candidate beside it.

    The fitted-pair gate is firmware-unconditional: the pair was
    fitted on fw v1.9.21 and is served on any firmware. Stored
    profiles are firmware-gated by optics_for, so a stored profile
    under a different firmware simply does not surface here -- no
    WARNING, nothing superseded, harmless; the pair serves either way.

    Full-globe guard: stabilization sweeps the view window anywhere, so a
    profile whose FOVs sum below 360 deg (true coverage holes) is never
    served — stored holes are skipped, a fresh hole falls back to bench
    defaults. Narrow joints (< 4 deg ramp) serve but cert-flag narrow_joint
    (blend ramp eats past coverage: cut + smear, eye-rejected on fb177)."""
    from steadycut.render.stitch import (FITTED_FOV_A, FITTED_FOV_B,
                                         FITTED_FOV_SERIAL, YAW_B_DEG)
    if serial_known and serial == FITTED_FOV_SERIAL:
        stored = optics_for(serial, fw)
        prof = {}
        if stored:
            # Whitelist carry-over: only these non-FOV fields cross
            # from the superseded profile into this serving. A drop-list
            # would leak any FOV-derived key (narrow_joint, score, ...)
            # the stored 184/186.5 profile happens to carry.
            prof = {k: stored[0][k]
                    for k in ("deflare_poly", "gain_default", "roll_b_deg",
                              "yaw_b_deg", "rim_onset_a_deg",
                              "rim_onset_b_deg")
                    if k in stored[0]}
        superseded = [p.get("id") for p in stored if p.get("id")]
        # The fitted yaw_b wins for this serial over any stored value
        # carried above: it is the per-body fit this gate exists to
        # serve, measured on this body, not a stored-profile guess.
        # The rim onsets carried above are NOT overwritten: the seam
        # bias is derived from them generically (derive_seam_bias),
        # so this body's measured onsets in its stored profile are
        # the input, and a body without them derives bias 0.
        prof.update({"id": None, "fov_a": FITTED_FOV_A,
                     "fov_b": FITTED_FOV_B, "fov_source": "fitted-pair",
                     "yaw_b_deg": YAW_B_DEG,
                     "superseded_optics": superseded})
        if superseded:
            print(f"CLI| WARNING optics {superseded} superseded by the "
                  f"fitted plateau-null pair ({FITTED_FOV_A:g}/"
                  f"{FITTED_FOV_B:g}) for serial {serial}; stored "
                  f"profile left on disk untouched")
        return prof, False
    from steadycut.render.sphere_maps import full_globe_ok
    pairs = _frames(source)
    if not pairs:
        return {"id": None, "fov_source": "default"}, True
    stored = (optics_for(serial, fw) if serial_known else [])
    fresh = fit(*pairs[0])
    ffa, ffb, _, _ = fresh
    fresh_ok, fresh_joint = full_globe_ok(ffa, ffb)
    scored = [(p, _score_profile(pairs, p["fov_a"], p["fov_b"]))
              for p in stored
              if "fov_a" in p and "fov_b" in p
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
        # The fresh fit opened coverage holes: serve bench defaults (full
        # globe), never the hole. Selection stays refused.
        from steadycut.render.stitch import LENS_FOV_A, LENS_FOV_B
        return {"id": None, "fov_a": LENS_FOV_A, "fov_b": LENS_FOV_B,
                "fov_source": "default"}, True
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
