"""Supertype for attributes of an IPG equilibrium solver."""
abstract type AbstractSolverAttribute end

"""
    TimeLimitSec()

Wall-clock budget in seconds for one equilibrium search. Solvers that support
this attribute return `nothing` by default and a `Float64` when a limit is set.
They accept finite, nonnegative real values, including zero, and clear the
limit when given `nothing` or positive `Inf`. Invalid values must raise an
`ArgumentError` without changing the configured limit.
"""
struct TimeLimitSec <: AbstractSolverAttribute end

"""
    RawOptimizerAttribute(name::AbstractString)

A solver-specific option identified by its exact name. Each solver defines
which names it supports and what values they accept.
"""
struct RawOptimizerAttribute <: AbstractSolverAttribute
    name::String

    RawOptimizerAttribute(name::AbstractString) = new(String(name))
end

"""
    supports_attribute(target, attribute_or_name)::Bool

Return whether an equilibrium solver supports an attribute. For an `IPGModel`,
query the attached solver and return `false` if none is attached. A string name
is shorthand for `RawOptimizerAttribute(name)`.

Solver packages opt in by implementing a method for their solver and attribute.
"""
function supports_attribute end

supports_attribute(::EquilibriumSolver, ::AbstractSolverAttribute) = false

function supports_attribute(model::IPGModel, attribute::AbstractSolverAttribute)
    solver = model.equilibrium_solver
    return solver !== nothing && supports_attribute(solver, attribute)
end

"""
    get_attribute(target, attribute_or_name)

Return the value of an attribute on an equilibrium solver. An `IPGModel`
delegates to its attached solver. A string name is shorthand for
`RawOptimizerAttribute(name)`. Throw `ArgumentError` for an unsupported
attribute or a model without an attached solver.
"""
function get_attribute end

function get_attribute(solver::EquilibriumSolver, attribute::AbstractSolverAttribute)
    throw(unsupported_attribute(solver, attribute))
end

function get_attribute(model::IPGModel, attribute::AbstractSolverAttribute)
    return get_attribute(attribute_solver(model), attribute)
end

"""
    set_attribute(target, attribute_or_name, value)::Nothing

Set an attribute on an equilibrium solver. An `IPGModel` delegates to its
attached solver. A string name is shorthand for `RawOptimizerAttribute(name)`.
Throw `ArgumentError` for an unsupported attribute or a model without an
attached solver.
"""
function set_attribute end

function set_attribute(solver::EquilibriumSolver, attribute::AbstractSolverAttribute, value)
    throw(unsupported_attribute(solver, attribute))
end

function set_attribute(model::IPGModel, attribute::AbstractSolverAttribute, value)
    return set_attribute(attribute_solver(model), attribute, value)
end

"""
    set_time_limit_sec(target, seconds)

Set the wall-clock time limit, in seconds, for an equilibrium search. The
target may be an equilibrium solver or an `IPGModel` with a solver attached.
The solver must support the `TimeLimitSec` attribute.
"""
function set_time_limit_sec(target::Union{EquilibriumSolver,IPGModel}, seconds)
    return set_attribute(target, TimeLimitSec(), seconds)
end

function supports_attribute(target::Union{EquilibriumSolver,IPGModel}, name::AbstractString)
    return supports_attribute(target, RawOptimizerAttribute(name))
end

function get_attribute(target::Union{EquilibriumSolver,IPGModel}, name::AbstractString)
    return get_attribute(target, RawOptimizerAttribute(name))
end

function set_attribute(target::Union{EquilibriumSolver,IPGModel}, name::AbstractString, value)
    return set_attribute(target, RawOptimizerAttribute(name), value)
end

function attribute_solver(model::IPGModel)
    solver = model.equilibrium_solver
    if solver === nothing
        throw(ArgumentError("Attach an equilibrium solver before accessing solver attributes"))
    end
    return solver
end

function unsupported_attribute(solver::EquilibriumSolver, attribute::AbstractSolverAttribute)
    return ArgumentError("$(typeof(solver)) does not support attribute $(repr(attribute))")
end
