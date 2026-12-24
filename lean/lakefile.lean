import Lake
open Lake DSL

package «QuantumGravity» where
  leanOptions := #[
    ⟨`pp.unicode.fun, true⟩,
    ⟨`autoImplicit, false⟩
  ]

require CausalSpectralClosures from git
  "https://github.com/aarontrowbridge/CausalSpectralClosures.git" @ "main"

@[default_target]
lean_lib «QuantumGravity» where
  roots := #[`QuantumGravity]
