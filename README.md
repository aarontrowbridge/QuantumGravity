# QuantumGravity

An exploratory project on one question: **what does positivity of spectral weights tell us about gravity?** It holds a short paper with our main result, a long exploratory manuscript that follows the idea into many directions, numerical scripts, and Lean 4 files.

This is not a theory of quantum gravity, and nothing here has been peer reviewed. Many of the ideas are speculative. Some worked out, some did not.

| Start here | |
|---|---|
| **Short paper** | [`paper/closures_gravity.pdf`](paper/closures_gravity.pdf), *Spectral closures and a positivity criterion for matter-dressed gravity* (7 pages, draft). When is the exchange of a graviton, dressed by many matter fields, free of ghosts and tachyons, and what happens otherwise? Lean files and a check script are in [`positivity/`](positivity/) |
| **Where each idea stands** | [`docs/STATUS_OF_IDEAS.md`](docs/STATUS_OF_IDEAS.md): what holds, what holds in part, what was set aside, and why |
| **What Lean checks** | [`docs/WHAT_IS_PROVED.md`](docs/WHAT_IS_PROVED.md): each theorem in plain words |
| **Exploratory manuscript** | [`paper/qg_spectral_closures_v35.pdf`](paper/qg_spectral_closures_v35.pdf) (71 pages). A working record of the exploration, stated more boldly than the evidence allows. Please read it together with the status page, which takes precedence |

## What holds

- **Positivity as a condition.** A propagator built from nonnegative spectral weights has no ghosts, and cutting a derivative expansion short produces them. This is known in substance. It is a necessary condition on a theory of gravity, not a theory.
- **An inequality for the Einstein–Hilbert density.** For metrics with fixed determinant, and with the sign of the Euclidean action, its first-derivative form lies between −1 and 2 times a sigma-model kinetic term. Proved in Lean (#123).
- **Mathematics of one lattice model.** Curvature and convexity formulas for SL(4,ℝ)/SO(4), and symmetries, bounds and a positive partition function for a sigma model on this space. The model is not gravity.
- **Three general theorems in Lean**, not tied to gravity: a stable-manifold theorem (#119), exponential decay on weighted graphs (#124), and the construction of a Hilbert space from a positive form (#132). All are known in kind.
- **A trade-off for theories with a classical gravitational field**, with a corrected formula. Mostly known. Present data are far too weak to test it.

## Limits

- **Names promise more than the statements.** Of the 104 theorems in the library, 10 are about a relevant mathematical object, 42 are general lemmas, 47 are arithmetic or elementary algebra, and 5 are conditional. "0 `sorry`" says only that each statement follows from its hypotheses. The header notes in the Lean files say so; the comments on single theorems are not corrected.
- **The open target in `qg_goal/` is flawed.** Constant observables satisfy it, so proving it would show nothing about gravity ([proof](qg_goal/known_defects/)).
- **Figures and scripts keep their working titles,** some of which say more than the status page supports.
- **The numbers are not predictions.** Several were fitted, or chosen after the data were known. The scripts also use different fixed-point values for the same theory.
- **Not everything was audited.** Items marked "not checked" on the status page should not be relied on.

## Build

Python 3.10 or later with `numpy` and `matplotlib`. For Lean, install [elan](https://github.com/leanprover/elan); the first build downloads Mathlib.

```bash
make verify    # path check, Python syntax, figure tests (redraws 9 figures), Lean build
make lean      # Lean build and list of axioms only
make figures   # draw all figures again into paper/figures/
make paper     # compile the exploratory manuscript (overwrites the v35 PDF)
```

These commands show that the code runs. They do not test the physics.

## Layout

| Folder | Content |
|---|---|
| `docs/` | status of each idea, and a plain-language guide to the Lean files |
| `paper/` | the short paper; the exploratory manuscript and its figures |
| `positivity/` | Lean files and a check script for the short paper |
| `lean/` | the Lean library; it uses [CausalSpectralClosures](https://github.com/aarontrowbridge/CausalSpectralClosures) |
| `qg_goal/` | a lattice model and two unproved target statements |
| `numerics/` | numerical scripts, stored results and figure scripts |

## Use of AI

The derivations, Lean files, scripts and the manuscript were written largely with AI systems, mainly Gemini. Claude audited the claims in December 2026 and wrote the present documentation. Both can be wrong, and no outside expert has checked either. The responsibility is with the author.

## Citation and licences

Please cite the repository with [`CITATION.cff`](CITATION.cff). Author: Aaron Trowbridge.

- Code and Lean files: PolyForm Noncommercial 1.0.0 ([`LICENSE-CODE`](LICENSE-CODE)).
- Paper and figures: CC BY-NC-SA 4.0 ([`LICENSE-PAPER`](LICENSE-PAPER)).
