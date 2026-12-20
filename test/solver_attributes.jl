@testsnippet AttributeSolverFixture begin
    using IPG

    mutable struct AttributeSolver <: IPG.EquilibriumSolver
        time_limit::Union{Nothing,Float64}
        verbose::Bool
    end
    AttributeSolver() = AttributeSolver(nothing, false)

    IPG.supports_attribute(::AttributeSolver, ::IPG.TimeLimitSec) = true
    IPG.get_attribute(solver::AttributeSolver, ::IPG.TimeLimitSec) = solver.time_limit

    function IPG.set_attribute(solver::AttributeSolver, ::IPG.TimeLimitSec, value)
        if value === nothing || (value isa Real && value == Inf)
            solver.time_limit = nothing
        elseif value isa Real && 0 <= value && isfinite(Float64(value))
            solver.time_limit = Float64(value)
        else
            throw(ArgumentError("Invalid time limit: $value"))
        end
        return nothing
    end

    function IPG.supports_attribute(::AttributeSolver, attribute::IPG.RawOptimizerAttribute)
        return attribute.name in ("time_limit", "verbose")
    end

    function IPG.get_attribute(solver::AttributeSolver, attribute::IPG.RawOptimizerAttribute)
        if attribute.name == "time_limit"
            return IPG.get_attribute(solver, IPG.TimeLimitSec())
        elseif attribute.name == "verbose"
            return solver.verbose
        end
        return invoke(IPG.get_attribute, Tuple{IPG.EquilibriumSolver,IPG.AbstractSolverAttribute}, solver, attribute)
    end

    function IPG.set_attribute(solver::AttributeSolver, attribute::IPG.RawOptimizerAttribute, value)
        if attribute.name == "time_limit"
            return IPG.set_attribute(solver, IPG.TimeLimitSec(), value)
        elseif attribute.name == "verbose"
            solver.verbose = value
            return nothing
        end
        return invoke(IPG.set_attribute, Tuple{IPG.EquilibriumSolver,IPG.AbstractSolverAttribute,Any}, solver, attribute, value)
    end

    struct UnsupportedSolver <: IPG.EquilibriumSolver end
    struct UnsupportedAttribute <: IPG.AbstractSolverAttribute end
end

"""
Check that IPG owns its accessors and that typed attributes, raw attributes, and
string names reach the solver attached to the model. Exercise the raw-only
`verbose` option and verify that replacing the solver switches which values
the model reads.
"""
@testitem "Solver attribute access and model forwarding" setup = [AttributeSolverFixture] begin
    import JuMP

    @test IPG.get_attribute !== JuMP.get_attribute
    @test IPG.set_attribute !== JuMP.set_attribute
    @test set_time_limit_sec === IPG.set_time_limit_sec

    solver = AttributeSolver()
    game = IPG.IPGModel(1, solver)
    time_limit = IPG.TimeLimitSec()
    alias = IPG.RawOptimizerAttribute(SubString("time_limit", 1, 10))

    @test alias.name == "time_limit"
    @test IPG.supports_attribute(solver, time_limit)
    @test IPG.supports_attribute(game, "time_limit")
    @test IPG.get_attribute(game, time_limit) === nothing
    @test IPG.set_time_limit_sec(solver, 60) === nothing
    @test IPG.get_attribute(game, alias) === 60.0
    @test IPG.set_time_limit_sec(game, 0) === nothing
    @test IPG.get_attribute(solver, time_limit) === 0.0

    @test IPG.supports_attribute(game, IPG.RawOptimizerAttribute("verbose"))
    @test !IPG.get_attribute(solver, "verbose")
    @test IPG.set_attribute(game, "verbose", true) === nothing
    @test IPG.get_attribute(solver, IPG.RawOptimizerAttribute("verbose")) === true

    IPG.set_solver!(game, AttributeSolver())
    @test IPG.get_attribute(game, "time_limit") === nothing
    @test IPG.get_attribute(solver, time_limit) === 0.0
end

"""
Verify that invalid time limits raise `ArgumentError` and preserve the previous
setting. Check that positive infinity and `nothing` both clear the limit.
"""
@testitem "Time limit values" setup = [AttributeSolverFixture] begin
    solver = AttributeSolver()
    time_limit = IPG.TimeLimitSec()

    IPG.set_time_limit_sec(solver, 4.5)
    for invalid in (-1, -Inf, NaN, "4.5")
        @test_throws ArgumentError IPG.set_time_limit_sec(solver, invalid)
        @test IPG.get_attribute(solver, time_limit) === 4.5
    end

    @test IPG.set_attribute(solver, time_limit, Float32(Inf)) === nothing
    @test IPG.get_attribute(solver, time_limit) === nothing
    IPG.set_attribute(solver, time_limit, 4.5)
    @test IPG.set_time_limit_sec(solver, nothing) === nothing
    @test IPG.get_attribute(solver, time_limit) === nothing
end

"""
Check that support queries return `false` and reads and writes raise
`ArgumentError` for unsupported attributes and for a model without a solver.
Cover typed attributes, unknown raw names, and case-sensitive string names.
"""
@testitem "Unsupported and unattached solver attributes" setup = [AttributeSolverFixture] begin
    solver = AttributeSolver()
    game = IPG.IPGModel(1, solver)
    for attribute in (UnsupportedAttribute(), IPG.RawOptimizerAttribute("missing"), "TIME_LIMIT")
        @test !IPG.supports_attribute(game, attribute)
        @test_throws ArgumentError IPG.get_attribute(game, attribute)
        @test_throws ArgumentError IPG.set_attribute(game, attribute, 1)
    end

    time_limit = IPG.TimeLimitSec()
    unsupported = UnsupportedSolver()
    @test !IPG.supports_attribute(unsupported, time_limit)
    @test_throws ArgumentError IPG.get_attribute(unsupported, time_limit)
    @test_throws ArgumentError IPG.set_attribute(unsupported, time_limit, 1)
    @test_throws ArgumentError IPG.set_time_limit_sec(unsupported, 1)

    unattached = IPG.IPGModel(1)
    for attribute in (time_limit, "time_limit")
        @test !IPG.supports_attribute(unattached, attribute)
        @test_throws ArgumentError IPG.get_attribute(unattached, attribute)
        @test_throws ArgumentError IPG.set_attribute(unattached, attribute, 1)
    end
end
