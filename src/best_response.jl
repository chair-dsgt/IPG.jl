"""
    get_best_response_model(model::IPGModel, player::Union{Int, String}, profile::Profile[, optimizer_factory])::Tuple{JuMP.Model, JuMP.ReferenceMap}

Build the best-response optimization problem of the player `player` from the IPG model `model`, with respect to `profile`.

The returned model is a copy of the player's optimization problem, with the same variable names and new references.
Its objective substitutes the opponent values for a pure profile or uses the probability-weighted payoff for a mixed profile.
Copied opponent parameters retain their values from the player's model.
Build a new best-response model to evaluate a different profile.

# Arguments
- `model`: the IPG model representing the game.
- `player::Union{Int, String}`: the player whose best-response problem is built.
- `profile::Profile`: must contain a strategy for every opponent. Each pure strategy, including each member of a mixed support, must assign all of that opponent's decision variables.
- `optimizer_factory`: if specified, sets the optimizer of the best response model.
"""
function get_best_response_model(model::IPGModel, player::Union{Int, String}, profile::Profile, optimizer_factory = nothing)::Tuple{JuMP.Model, JuMP.ReferenceMap}
    player_id = get_player_id(model, player)
    strategies_others = [strategy(profile, id) for id in eachindex(model.players) if id != player_id]
    supports = [strategy isa PureStrategy ? [strategy] : strategy.supp for strategy in strategies_others]
    probabilities = [strategy isa PureStrategy ? [1.0] : strategy.probs for strategy in strategies_others]

    for (strategy, support) in zip(strategies_others, supports)
        variables = get_player_variables(model.players[strategy.id])
        for pure_strategy in support, variable in variables
            if !haskey(pure_strategy.variable_values, variable)
                throw(ArgumentError("Strategy for player $(strategy.id) is missing a value for variable $variable"))
            end
        end
    end

    player_model = model.players[player_id]
    var_to_param_map = model.var_to_param_maps[player_id]
    best_response_model, reference_map = JuMP.copy_model(player_model)

    payoff_function = JuMP.objective_function(player_model, JuMP.QuadExpr)
    expected_payoff = zero(JuMP.QuadExpr)

    for (probs, strats) in zip(Iterators.product(probabilities...), Iterators.product(supports...))
        parameter_values = Dict{JuMP.VariableRef, Float64}()
        for strat in strats
            for (var, val) in strat.variable_values
                if haskey(var_to_param_map, var)
                    parameter_values[var_to_param_map[var]] = val
                end
            end
        end

        scenario_payoff = replace_param_with_val(payoff_function, parameter_values, reference_map)
        JuMP.add_to_expression!(expected_payoff, prod(probs; init = 1.0), scenario_payoff)
    end

    JuMP.drop_zeros!(expected_payoff)
    objective = isempty(JuMP.quad_terms(expected_payoff)) ? expected_payoff.aff : expected_payoff
    JuMP.set_objective_function(best_response_model, objective)

    if optimizer_factory !== nothing
        JuMP.set_optimizer(best_response_model, optimizer_factory)
    end

    return best_response_model, reference_map
end

"""
    best_response(model::IPGModel, player::Union{Int, String}, profile::Profile, optimizer_factory)::PureStrategy

Return the best response strategy of the player `player` from the IPG model `model`, with respect to `profile`.

This function builds the best-response model, calls `optimize!` on it, and returns the resulting strategy.

# Arguments
- `model`: the IPG model representing the game.
- `player::Union{Int, String}`: the player that will respond optimally to profile.
- `profile::Profile`: must contain a complete strategy for every opponent, as required by `get_best_response_model`.
- `optimizer_factory`: sets the optimizer of the best response model.
"""
function best_response(model::IPGModel, player::Union{Int, String}, profile::Profile, optimizer_factory; timelimit::Float64=Inf)::PureStrategy
    player_id = get_player_id(model, player)
    player_model = model.players[player_id]

    best_response_model, reference_map = get_best_response_model(model, player_id, profile, optimizer_factory)
    JuMP.set_silent(best_response_model)
    if isfinite(timelimit) JuMP.set_time_limit_sec(best_response_model, timelimit) end
    JuMP.optimize!(best_response_model)

    variable_values = Dict{JuMP.VariableRef, Float64}()
    for var in get_player_variables(player_model)
        best_response_var = reference_map[var]
        variable_values[var] = JuMP.value(best_response_var)
    end

    return PureStrategy(player_id, variable_values)
end
