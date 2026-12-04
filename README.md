# TensorLinearSolveLab

Small linear-solve strategies for TensorKit tensor maps, extracted from PMPSLab.
It has no dependency on MPS types, transfer environments, sweeps or execution.

## Start reviewing here

Run each example from this directory with `julia --project=. examples/<file>`:

1. [01_left_and_right.jl](examples/01_left_and_right.jl): solve `A*x=b` and `x*A=b`.
2. [02_initial_guess.jl](examples/02_initial_guess.jl): return a corrected tensor without modifying the guess.
3. [03_krylov_action.jl](examples/03_krylov_action.jl): supply a right-action closure instead of a materialized tensor map.

Then read [src/solve.jl](src/solve.jl). The other source files only define the
module and import AlgorithmsInterface.

## Interface

| Call | Equation |
| --- | --- |
| `ldiv(solver, A, b)` | `A*x = b` |
| `rdiv(solver, A, b)` | `x*A = b` |
| `ldiv(solver, x0, A, b)` | Left solve using an initial guess |
| `rdiv(solver, x0, A, b)` | Right solve using an initial guess |
| `rdiv(krylov, x0, action, b)` | Right solve with `action(x) = x*A` |

`A` comes before `b` even for right division. These calls return a new tensor;
they do not mutate `x0` or `b`. Direct solvers with an initial guess compute a
residual correction. KrylovSolve requires an explicit initial guess.

- `LUSolve`: delegates to TensorKit's backslash or slash operation.
- `LDLTSolve`: explicitly uses pivoted Bunch–Kaufman LDLᴴ factorization
  (LDLᵀ for real blocks), including for matrix right-hand sides; supports
  nonsingular Hermitian indefinite blocks;
  the concrete factorization is selected by LinearAlgebra.
- `CholeskySolve`: explicitly performs blockwise Cholesky; requires positive-definite blocks.
- `KrylovSolve(algorithm=...)`: delegates to KrylovKit and warns on nonconvergence.

`AbstractSolve` is a qualified extension interface. The current matrix-free
entry point accepts a function for **right** division. This extraction preserves
the existing algorithm and API; it does not add a general linear-operator framework.

Solver policies use `Base.@kwdef`; `AbstractSolve` inherits
`AlgorithmsInterface.Algorithm`, and `DenseSolve` groups the direct solvers.
`KrylovSolve(algorithm=...)` preserves the supplied KrylovKit algorithm and infers
its type parameter. AlgorithmsInterface owns algorithm display; this package adds
no solver-specific display, equality, hash or configuration registry.

Applications own serialization. Former ExperimentLab configuration JSON and
`@config` calls should be replaced with ordinary constructors and application settings.

## Local setup

Run:

```sh
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --project=. -e 'using Pkg; Pkg.test()'
```

Runtime dependencies: TensorKit, LinearAlgebra, KrylovKit, AlgorithmsInterface.
No package has been published by this extraction.

## Attribution

The blockwise solve implementation was moved from PMPSLab and follows the
approach in TNRKit's `src/utility/hermitian_tensor.jl`. TensorKit provides tensor
spaces and block storage; LinearAlgebra and KrylovKit provide the solve kernels.
