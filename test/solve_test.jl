# Tests for src/solve.jl — block-wise linear solvers
# Each solver is tested against the naive backslash on a dense matrix.

using Test
using TensorLinearSolveLab: LUSolve, LDLTSolve, CholeskySolve, KrylovSolve, ldiv, rdiv
using TensorKit
using LinearAlgebra: Hermitian, I, bunchkaufman
using KrylovKit: GMRES

# Exercise ordinary and symmetry-graded tensor maps.
@testset "LUSolve" begin
    # Dense: Hermitian matrix
    M = randn(ComplexF64, 4, 4)
    A = TensorMap(M + M', ℂ^2 ⊗ ℂ^2, ℂ^2 ⊗ ℂ^2)   # Hermitian
    b = randn(ComplexF64, ℂ^2 ⊗ ℂ^2, ℂ^1)

    x = ldiv(LUSolve(), A, b)
    @test x ≈ A \ b
end

@testset "LDLTSolve" begin
    M = randn(ComplexF64, ℂ^2 ⊗ ℂ^2, ℂ^2 ⊗ ℂ^2)
    A = M + M'
    b = randn(ComplexF64, ℂ^2 ⊗ ℂ^2, ℂ^1)

    x_lu = A \ b
    x_ldlt = ldiv(LDLTSolve(), A, b)
    @test x_ldlt ≈ x_lu rtol=1e-10
end

@testset "LDLTSolve uses pivoted Hermitian factorization for matrix RHS" begin
    # Nonzero complex off-diagonals and zero diagonal require indefinite pivoting.
    M = ComplexF64[0 1+2im 0.3-im; 1-2im 0 -0.7+im; 0.3+im -0.7-im 0]
    B = ComplexF64[1 0.2im; -0.3+im 2; 0.7 -1im]
    A = TensorMap(M, ℂ^3, ℂ^3)
    b = TensorMap(B, ℂ^3, ℂ^2)
    c = TensorMap(Matrix(B'), ℂ^2, ℂ^3)
    for uplo in (:U, :L)
        F = bunchkaufman(Hermitian(M, uplo))
        left = ldiv(LDLTSolve(), A, b; uplo)
        right = rdiv(LDLTSolve(), A, c; uplo)
        # Exact agreement deliberately checks the chosen numerical algorithm:
        # Hermitian(M) \ B silently uses LU for matrix RHS in Julia 1.12.
        @test convert(Array, left) == F \ B
        @test convert(Array, right) == (F \ B)'
        @test A * left ≈ b
        @test right * A ≈ c
        @test ldiv(LDLTSolve(), b, A, b; uplo) ≈ left
        @test rdiv(LDLTSolve(), c, A, c; uplo) ≈ right
    end
end

@testset "CholeskySolve" begin
    M = randn(ComplexF64, ℂ^2 ⊗ ℂ^2, ℂ^2 ⊗ ℂ^2)
    A = M * M' + id(ℂ^2 ⊗ ℂ^2)   # strictly PD
    b = randn(ComplexF64, ℂ^2 ⊗ ℂ^2, ℂ^1)

    x_lu = A \ b
    x_chol = ldiv(CholeskySolve(), A, b)
    @test x_chol ≈ x_lu rtol=1e-10
end

@testset "KrylovSolve" begin
    M = randn(Float64, ℝ^2 ⊗ ℝ^2, ℝ^2 ⊗ ℝ^2)
    A = M * M' + id(ℝ^2 ⊗ ℝ^2)
    b = randn(Float64, ℝ^2 ⊗ ℝ^2, ℝ^1)
    x0 = zero(b)

    x_lu = A \ b
    x_kry = ldiv(KrylovSolve(; algorithm=GMRES(; maxiter=100, tol=1e-12)), x0, A, b)
    @test x_kry ≈ x_lu rtol=1e-10
end

@testset "right-division solver protocol" begin
    M = randn(ComplexF64, ℂ^4, ℂ^4)
    A = M * M' + id(ℂ^4)
    b = randn(ComplexF64, ℂ^2, ℂ^4)
    x0 = zero(b)
    expected = b / A

    for solver in (LUSolve(), LDLTSolve(), CholeskySolve())
        @test rdiv(solver, x0, A, b) ≈ expected rtol=1e-10
    end

    krylov = KrylovSolve(; algorithm=GMRES(; maxiter=100, tol=1e-12))
    @test rdiv(krylov, x0, A, b) ≈ expected rtol=1e-10
    @test rdiv(krylov, x0, x -> x * A, b) ≈ expected rtol=1e-10
end

@testset "Graded space (Z2Irrep)" begin
    V = Z2Space(0 => 2, 1 => 1)
    R = Z2Space(0 => 1)                   # trivial domain
    A = rand(ComplexF64, V ← V)
    A = (A + A') / 2 + one(A)             # Hermitian, diagonally shifted
    b = rand(ComplexF64, V ← R)

    x_lu = A \ b
    @test ldiv(LUSolve(), A, b) ≈ x_lu
    @test ldiv(LDLTSolve(), A, b) ≈ x_lu rtol=1e-10
end

@testset "direct solvers on product spaces" begin
    # Direct solver dispatch also supports product spaces.
    A = TensorMap(randn(ComplexF64, 3, 3) |> M -> M * M' + I,
                  ℂ^1 ⊗ ℂ^3 ← ℂ^1 ⊗ ℂ^3)
    b = TensorMap(randn(ComplexF64, 3, 1), ℂ^1 ⊗ ℂ^3, ℂ^1)

    for solver in (LUSolve(), LDLTSolve(), CholeskySolve())
        x = ldiv(solver, A, b)
        @test x ≈ A \ b rtol=1e-10
    end
end
