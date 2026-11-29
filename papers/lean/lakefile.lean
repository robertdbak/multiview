import Lake
open Lake DSL

package «minimal_core» where
  leanOptions := #[⟨`autoImplicit, false⟩]

@[default_target]
lean_lib «MinimalCore» where
  roots := #[`MinimalCore]
