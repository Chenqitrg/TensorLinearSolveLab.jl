import AlgorithmsInterface as AI
import KrylovKit

@testset "native solver policies and keyword construction" begin
    @test TensorLinearSolveLab.AbstractSolve <: AI.Algorithm
    @test TensorLinearSolveLab.DenseSolve <: TensorLinearSolveLab.AbstractSolve
    for Solver in (LUSolve, LDLTSolve, CholeskySolve)
        solver = Solver()
        @test solver isa AI.Algorithm
        @test typeof(solver)(;) isa Solver
        @test which(show, (IO, MIME"text/plain", typeof(solver))) ===
              which(show, (IO, MIME"text/plain", AI.Algorithm))
    end
    algorithm = KrylovKit.GMRES(maxiter=12, tol=1e-10)
    solver = KrylovSolve(; algorithm)
    @test solver isa AI.Algorithm
    @test solver.algorithm === algorithm
    @test typeof(solver) === KrylovSolve{typeof(algorithm)}
    @test typeof(solver)(; algorithm).algorithm === algorithm
    @test KrylovSolve(algorithm).algorithm === algorithm
    @test !isdefined(TensorLinearSolveLab, :CONFIG_REGISTRY)
    loaded = Set(pkg.name for pkg in keys(Base.loaded_modules))
    for name in ("ExperimentLab", "Configurations", "PMPSLab", "MPSKit", "ExecutionLab")
        @test !(name in loaded)
    end
end

@testset "initial guesses preserve inputs and solve both equations" begin
    V = ℂ^3
    M = randn(ComplexF64, V, V)
    A = M * M' + id(V)
    left_rhs = randn(ComplexF64, V, ℂ^2)
    right_rhs = randn(ComplexF64, ℂ^2, V)
    for solver in (LUSolve(), LDLTSolve(), CholeskySolve())
        x0 = randn(ComplexF64, V, ℂ^2)
        before = copy(x0)
        x = ldiv(solver, x0, A, left_rhs)
        @test A * x ≈ left_rhs
        @test x0 == before
        y0 = randn(ComplexF64, ℂ^2, V)
        before = copy(y0)
        y = rdiv(solver, y0, A, right_rhs)
        @test y * A ≈ right_rhs
        @test y0 == before
        @test_throws SpaceMismatch ldiv(solver, A, right_rhs)
        @test_throws SpaceMismatch rdiv(solver, A, left_rhs)
    end
end
