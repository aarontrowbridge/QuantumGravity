# Known defect of the second target

`V2TargetTrivial.lean` shows that the statement left open in [`QGContinuumTargetHardened.lean`](../QGContinuumTargetHardened.lean) can be satisfied without any gravity. Constant observables have all required properties (`hardened_v2_data_trivial`, standard axioms only). So a proof of the open statement would show nothing about gravity.

The file is self-contained: it repeats the definitions of the target, copied from the two target files and from `lean/`, so that it can be compiled on its own with Mathlib:

```bash
cd lean && lake env lean -DautoImplicit=false ../qg_goal/known_defects/V2TargetTrivial.lean
```

If the target files change, the copy has to be compared again.
