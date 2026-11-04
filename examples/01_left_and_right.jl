# Run from TensorLinearSolveLab: julia --project=. examples/01_left_and_right.jl
using TensorLinearSolveLab
using TensorKit
using Test

V = ℂ^2
A = TensorMap([4.0 1.0; 1.0 3.0], V, V)
b = TensorMap(reshape([1.0, 2.0], 2, 1), V, ℂ^1)
c = TensorMap(reshape([1.0, 2.0], 1, 2), ℂ^1, V)

# The operator A comes before the right-hand side in BOTH interfaces.
for solver in (LUSolve(), LDLTSolve(), CholeskySolve())
    x = ldiv(solver, A, b)  # A * x = b
    y = rdiv(solver, A, c)  # y * A = c
    @test A * x ≈ b
    @test y * A ≈ c
end
println("All three direct strategies solve left and right tensor equations.")
nothing
