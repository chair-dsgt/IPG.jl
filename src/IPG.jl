module IPG

using JuMP: JuMP, Parameter

include("equilibrium_solver.jl")
include("model.jl")
include("solver_attributes.jl")
include("strategies.jl")
include("solver_interface.jl")
include("variables.jl")
include("constraints.jl")
include("payoff.jl")
include("best_response.jl")
include("find.jl")

export IPGModel, set_solver!, EquilibriumSolver
export PureStrategy, MixedStrategy, Strategy, Profile
export @variable, @constraint, @payoff
export set_time_limit_sec
export find_equilibrium!, find_all_equilibria!
export equilibrium, equilibria, termination_status
export payoff_value, payoff
export get_best_response_model, best_response
export value

end
