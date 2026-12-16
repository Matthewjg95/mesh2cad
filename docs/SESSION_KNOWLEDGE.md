# Session knowledge: mesh2cad

Notes recovered from Claude Code sessions on Sep 25–29 and Oct 7, 2026, captured so they aren't lost in chat history. Items marked (unconfirmed) need Matthew's check.

## Sketch Asset Library (work only on unmerged branches)

- **Scope Matthew asked for:** five steps: save a sketch, persist it, browse saved sketches, reload one, and export it to DXF/SVG. No cloud, no marketplace, no AI features.
  _Source: "Sketch Asset Library implementation" session, Oct 7, 2026_
- **Status checked Dec 16, 2026: none of it is in main.** PR #16 (`feature/sketch-asset-library` → `main`) is an open draft with no reviews. It is stacked on three other open PRs:
  - #7 `codex/sketch-assets-import-contract` → `agent/sketch-assets-v1`
  - #8 `codex/sketch-assets-geometry-validation` → `agent/sketch-assets-v1`
  - #9 `codex/sketch-assets-v1-roundtrip` → #8's branch
  `agent/sketch-assets-v1` itself is not merged into main. Merge order matters: #9 imports export modules that don't exist until #7's `__init__.py` lands.
  _Source: "Sketch Asset Library implementation" session, Oct 7, 2026 (PR states re-checked on GitHub Dec 16, 2026)_
- `docs/SKETCH_ASSETS.md` exists only on the feature branch.
  _Source: "Sketch Asset Library implementation" session, Oct 7, 2026_
- **Demo plate volumes** from the round-trip check: 11,461.5 mm³ and about 13,449 mm³.
  _Source: "Sketch Asset Library implementation" session, Oct 7, 2026_

## Test environment gotchas

- **`cadquery-ocp` 8.0 breaks the test suite.** `requirements.txt` says `cadquery-ocp>=7.7`, so a fresh install pulls 8.0, where `TopoDS.Shell_s` was renamed. Baseline on main with 8.0 showed 45 failures. The PR #16 body says 41 failures (unconfirmed which count is right; the session's own run at 01:55 showed 45).
  _Source: "Sketch Asset Library implementation" session, Oct 7, 2026_
- **Working setup used:** `cadquery-ocp==7.9.3` plus `manifold3d` (`manifold3d` is not in `requirements.txt`). With that, main's baseline is 88 passed, and the full suite with the PR stack is 149 passed. Neither pin is in main's `requirements.txt` yet.
  _Source: "Sketch Asset Library implementation" session, Oct 7, 2026_
- The repo has no CI workflow and no PR template, so nothing catches the OCP 8 break automatically.
  _Source: "Sketch Asset Library implementation" session, Oct 7, 2026_

## Open housekeeping (from the Sep 29 GitHub audit, still open Dec 16, 2026)

- Experiment PRs #5 and #6 are still open, as are their tracking issues #2 and #3, and PR #13.
  _Source: "Repository housekeeping" session, Sep 29, 2026_
- Issues #14 and #15 are duplicates ("Claude handoff: package ShadowScan Android MVP", filed 20 seconds apart). One can be closed. The spin-out may already be done, since the `shadowscan-mobile` repo exists (unconfirmed).
  _Source: "Repository housekeeping" session, Sep 29, 2026_
- The audit recommended turning on Dependabot for mesh2cad (Claude's recommendation; not done as of the audit).
  _Source: "Repository housekeeping" session, Sep 29, 2026_
