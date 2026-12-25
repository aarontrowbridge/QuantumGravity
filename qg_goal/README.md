# Goal files

This folder defines a lattice model, states two target theorems that are **not proved**, and contains lemmas around them. It is separate from the library in `lean/`.

## Known defects

1. **The hardened target (v2) is trivially satisfiable.** The observables `obs`, the reference measures, the form `B_OS` and the maps `T_euclid` are free. They are not tied to the metric field or to each other. The following choice meets every condition of `HardenedQGOSAxioms4DData`:
   - `obs k n f` is the constant 1 for n = 4 and 0 otherwise. The average of a constant is that constant, so the limits exist, all invariances hold, and the connected four-point function is 1 ≠ 0.
   - `μ_ref` is a point mass at the flat metric, so the partition function is positive.
   - `B_OS` pairs two coordinates of the test-function space, which gives two orthogonal states, and `T_euclid` is the identity.
   - η = 1, and the "running coupling" is α₀·2⁻ᵏ.

   This was also compiled in Lean outside this repository, with the standard axioms only. The first version (v1) has the same defect; there all correlation functions may be zero.
   **So a proof of `subgoal_1` would show nothing about gravity.** The same holds for the reductions to it, such as `MinimalQGBalabanInput → HardenedConstructive4DQGSolution`, because their inputs can be met in the same way.
2. **Fixing the observables is not enough.**
   - As written, κ² is constant while the lattice spacing a goes to 0. The action per link then scales like a²/κ² and vanishes, so neighbouring sites decouple.
   - If κ² is scaled with a² to prevent this, as a stricter third version would need, the target is expected to be false. Interactions with two derivatives are irrelevant in four dimensions, so the coupling at a fixed distance r falls like (a/r)². The limit should be a free field, but the target asks for a nonzero connected four-point function. This is power counting, not a proof.
3. **The model is not gravity.** `qgBareAction4D` adds the term c_H Σ‖g⁻¹∂g‖² to the Einstein–Hilbert density. This makes it a sigma model on SL(4,ℝ)/SO(4). It is not invariant under changes of coordinates, and the target contains no condition that would restore this.
4. **Reflection positivity of the model is not proved.** The lemmas prove it for kernels that are assumed to have a positive form.


## Files

| File | Content |
|---|---|
| `QGContinuumTarget.lean` | the lattice model, first target (`sorry`), and a reduction from assumed data to a Hilbert space |
| `QGContinuumTargetHardened.lean` | second target (`sorry`) and its reduction |
| `SubGoal1LiteralSL4MeasureAndGaussianBridge.lean` | exponential coordinates, a reference measure with bounded fields, positive partition function on a finite lattice |
| `SubGoal1LiteralMeasureOSRP.lean` | symmetries of the lattice action, basic properties of averages |
| `SubGoal1CurvedSL4HessianAndBrascampLieb.lean` | lower bounds for the action, quadratic forms, facts about one-variable integrals |
| `SubGoal1Bridge.lean` | time reflection, positivity of given kernels, a conditional reduction |
| `SubGoal1AnalyticBounds.lean` | numerical bounds and a scalar recursion |
| `SubGoal1BalabanMasterReduction.lean` | a conditional reduction from `MinimalQGBalabanInput` |

The `SubGoal1` files contain no `sorry`. What their main theorems say is listed in [`docs/WHAT_IS_PROVED.md`](../docs/WHAT_IS_PROVED.md), section 2. The parts about the finite lattice model are real, if modest, results.

## Check the files

All other files import `QGContinuumTarget`, and some also `QGContinuumTargetHardened`. These two must be compiled first:

```bash
cd lean && lake build
out=$(mktemp -d)
export LEAN_PATH="$out:$(lake env printenv LEAN_PATH)"
for t in QGContinuumTarget QGContinuumTargetHardened; do
  lean -R ../qg_goal -o "$out/$t.olean" "../qg_goal/$t.lean"
done
for f in ../qg_goal/SubGoal1*.lean; do lean "$f"; done
```

Lean reports `sorryAx` for the two targets and for the existence theorems that use them. These commands were not run again when this page was written.
