using AlgorithmConfigLab: @config, config_registry, configspec, construct_config

@testset "standalone solver configuration" begin
    for solver in (LUSolve(), LDLTSolve(), CholeskySolve())
        registry = config_registry(typeof(solver))
        @test construct_config(configspec(solver; registry); registry) == solver
    end
    solver = @config "TensorLinearSolveLab.CholeskySolve"
    @test solver isa CholeskySolve
    loaded = Set(pkg.name for pkg in keys(Base.loaded_modules))
    for name in ("MPSSplitLab", "PMPSLab", "MPSKit", "ExecutionLab")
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
