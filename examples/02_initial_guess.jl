# Run from TensorLinearSolveLab: julia --project=. examples/02_initial_guess.jl
using TensorLinearSolveLab
using TensorKit
using Test

V = ℂ^2
A = TensorMap([4.0 1.0; 1.0 3.0], V, V)
b = TensorMap(reshape([1.0, 2.0], 2, 1), V, ℂ^1)
x0 = TensorMap(reshape([0.1, 0.2], 2, 1), V, ℂ^1)
before = copy(x0)

# A direct strategy solves for the residual correction, then returns a new x.
x = ldiv(CholeskySolve(), x0, A, b)
@test A * x ≈ b
@test x0 == before
@test x !== x0
println("The initial guess is preserved; the returned tensor solves A*x=b.")
nothing
