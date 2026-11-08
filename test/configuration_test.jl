import ExperimentLab, KrylovKit
using ExperimentLab: @config, configtree
using Configurations: to_dict, from_dict

@testset "standalone solver configuration" begin
    for solver in (LUSolve(), LDLTSolve(), CholeskySolve())
        @test from_dict(typeof(solver), to_dict(solver)) == solver
    end
    solver = @config "TensorLinearSolveLab.CholeskySolve"
    @test solver isa CholeskySolve
    loaded = Set(pkg.name for pkg in keys(Base.loaded_modules))
    for name in ("MPSSplitLab", "PMPSLab", "MPSKit", "ExecutionLab")
        @test !(name in loaded)
    end
end

@testset "Krylov wrapper identity does not guess external algorithms" begin
    solver = KrylovSolve(algorithm=KrylovKit.GMRES(maxiter=12))
    registry = ExperimentLab.config_registry(typeof(solver))
    @test ExperimentLab.config_record(registry, solver)["type"] == "TensorLinearSolveLab.KrylovSolve"
    io = IOBuffer()
    ExperimentLab.writeconfig(io, solver)
    @test_throws ArgumentError ExperimentLab.readconfig(seekstart(io), registry)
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
@testset "TensorLinearSolveLab configuration identities" begin
    for config in (LUSolve(), LDLTSolve(), CholeskySolve()), defaults in (true, false)
        registry = ExperimentLab.config_registry(typeof(config))
        record = ExperimentLab.config_record(registry, config; include_defaults=defaults)
        @test record["type"] == "TensorLinearSolveLab." * string(nameof(typeof(config)))
        @test haskey(record, "parameters")
        io = IOBuffer()
        ExperimentLab.writeconfig(io, config; include_defaults=defaults)
        text = String(take!(io))
        @test isequal(ExperimentLab.readconfig(IOBuffer(text), typeof(config)), config)
        @test isequal(ExperimentLab.readconfig(IOBuffer(text), registry), config)
    end
end
