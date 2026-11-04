# Run from TensorLinearSolveLab: julia --project=. examples/03_krylov_action.jl
using TensorLinearSolveLab
using TensorKit
using KrylovKit: GMRES
using Test

V = ℂ^2
A = TensorMap([4.0 1.0; 1.0 3.0], V, V)
b = TensorMap(reshape([1.0, 2.0], 1, 2), ℂ^1, V)
solver = KrylovSolve(algorithm=GMRES(maxiter=100, tol=1e-12))
x0 = zero(b)

# For right division, the action must compute x*A. In a larger application it
# can contract factored operators without ever assembling the full operator.
action = x -> x * A
x = rdiv(solver, x0, action, b)
@test x * A ≈ b
@test x ≈ rdiv(CholeskySolve(), A, b)
@test iszero(x0)
println("A Krylov action and a direct solve give the same result.")
nothing
