@testitem "get_best_response_model copies the player problem" setup = [IPGFixtures, SCIPOptimizer] begin
    game = get_example_two_player_game()
    x1 = only(IPG.get_player_variables(game.players[1]))
    x2 = only(IPG.get_player_variables(game.players[2]))
    parameter = game.var_to_param_maps[1][x2]
    original_objective = JuMP.objective_function(game.players[1])

    profile = IPG.PureStrategy[IPG.PureStrategy(2, Dict(x2 => 4.0))]

    best_response_model, reference_map = IPG.get_best_response_model(game, 1, profile, scip_optimizer)

    @test best_response_model !== game.players[1]
    @test JuMP.solver_name(best_response_model) == "SCIP"

    copied_parameter = reference_map[parameter]
    @test JuMP.parameter_value(copied_parameter) == JuMP.parameter_value(parameter)
    objective = JuMP.objective_function(best_response_model)
    @test objective isa JuMP.QuadExpr
    @test JuMP.coefficient(objective, reference_map[x1], reference_map[x1]) == -1.0
    @test JuMP.coefficient(objective, reference_map[x1]) == 4.0
    @test JuMP.coefficient(objective, reference_map[x1], copied_parameter) == 0.0

    @test JuMP.parameter_value(parameter) == 0.0
    @test JuMP.isequal_canonical(JuMP.objective_function(game.players[1]), original_objective)
    @test JuMP.solver_name(game.players[1]) == "No optimizer attached."

    # The copy carries the player's own variable and constraint.
    @test length(IPG.get_player_variables(best_response_model)) == 1
    @test JuMP.num_constraints(best_response_model; count_variable_in_set_constraints = false) == 1
    @test JuMP.objective_sense(best_response_model) == JuMP.MAX_SENSE
end

@testitem "Pure and probability-one mixed profiles give the same affine best response" setup = [IPGFixtures, HiGHSOptimizer] begin
    game = get_rock_paper_scissors_game()
    r1, p1, s1 = IPG.get_player_variables(game.players[1])
    r2, p2, s2 = IPG.get_player_variables(game.players[2])

    rock = IPG.PureStrategy(2, Dict(r2 => 1.0, p2 => 0.0, s2 => 0.0))
    mixed_rock = IPG.MixedStrategy(2, [1.0], [rock])

    for profile in (IPG.PureStrategy[rock], IPG.Strategy[mixed_rock])
        model, reference_map = IPG.get_best_response_model(game, 1, profile, highs_optimizer)
        objective = JuMP.objective_function(model)
        @test objective isa JuMP.AffExpr
        @test Dict(var => coef for (coef, var) in JuMP.linear_terms(objective)) ==
            Dict(reference_map[p1] => 1.0, reference_map[s1] => -1.0)
        @test JuMP.constant(objective) == 0.0
        @test JuMP.coefficient(objective, reference_map[r1]) == 0.0

        JuMP.set_silent(model)
        JuMP.optimize!(model)
        @test JuMP.termination_status(model) == JuMP.MOI.OPTIMAL
        @test JuMP.objective_value(model) ≈ 1.0

        response = IPG.best_response(game, 1, profile, highs_optimizer)
        @test (IPG.value(response, r1), IPG.value(response, p1), IPG.value(response, s1)) == (0.0, 1.0, 0.0)
    end
end

@testitem "An empty opponent profile preserves the single-player payoff" setup = [IPGFixtures] begin
    game = IPG.IPGModel(1)
    IPG.@variable(game, 1, x)
    IPG.@payoff(game, 1, Min, 2 * x + 3)

    model, reference_map = IPG.get_best_response_model(game, 1, IPG.Strategy[])
    objective = JuMP.objective_function(model)
    @test JuMP.objective_sense(model) == JuMP.MIN_SENSE
    @test objective isa JuMP.AffExpr
    @test JuMP.coefficient(objective, reference_map[x]) == 2.0
    @test JuMP.constant(objective) == 3.0
end

@testitem "Best-response models require complete opponent strategies" setup = [IPGFixtures] begin
    game = IPG.IPGModel(2)
    IPG.@variable(game, 1, x)
    IPG.@variable(game, 2, y)
    IPG.@variable(game, 2, z)
    IPG.@payoff(game, 1, Max, x * y)

    partial = IPG.PureStrategy(2, Dict(y => 2.0))
    complete = IPG.PureStrategy(2, Dict(y => 2.0, z => 3.0))
    mixed = IPG.MixedStrategy(2, [0.5, 0.5], [complete, partial])
    for profile in (IPG.PureStrategy[partial], IPG.Strategy[mixed])
        @test_throws ArgumentError("Strategy for player 2 is missing a value for variable z") IPG.get_best_response_model(game, 1, profile)
    end
    @test_throws ArgumentError("No strategy found for player 2") IPG.get_best_response_model(game, 1, IPG.Strategy[])
end

@testitem "Best-response payoffs require values for all parameters" setup = [IPGFixtures] begin
    game = IPG.IPGModel(1)
    IPG.@variable(game, 1, x)
    player_model = game.players[1]
    JuMP.@variable(player_model, p in JuMP.Parameter(2.0))

    for payoff in (x + p, x * p)
        JuMP.@objective(player_model, Max, payoff)
        @test_throws ArgumentError("Missing payoff value for parameter p") IPG.get_best_response_model(game, 1, IPG.Strategy[])
    end
end

# Covers: best_response on pure profiles, checked against
# the analytic best-response map and its fixed point.
@testitem "best_response matches the closed-form optimum" setup = [IPGFixtures, SCIPOptimizer] begin
    game = get_example_two_player_game()
    x1 = only(IPG.get_player_variables(game.players[1]))
    x2 = only(IPG.get_player_variables(game.players[2]))

    # Player 1 maximizes -x1^2 + x1 * x2 over x1 >= 0, so the best response to
    # x2 is x2 / 2, clipped at 0.
    for x2_value in [0.0, 4.0, 10.0]
        profile = IPG.PureStrategy[IPG.PureStrategy(2, Dict(x2 => x2_value))]
        response = IPG.best_response(game, 1, profile, scip_optimizer)

        @test response isa IPG.PureStrategy
        @test response.id == 1
        @test Set(keys(response.variable_values)) == Set([x1])
        @test IPG.value(response, x1) ≈ x2_value / 2 atol = 1e-5
    end

    # The equilibrium (0, 0) is a fixed point of the best-response map: no
    # player can improve by deviating from it.
    equilibrium_profile = IPG.PureStrategy[
        IPG.PureStrategy(1, Dict(x1 => 0.0)),
        IPG.PureStrategy(2, Dict(x2 => 0.0)),
    ]
    for player_id in 1:2
        others = IPG.Strategy[s for s in equilibrium_profile if s.id != player_id]
        response = IPG.best_response(game, player_id, others, scip_optimizer)
        deviating = IPG.Strategy[s.id == player_id ? response : s for s in equilibrium_profile]

        @test IPG.payoff(game, player_id, deviating) ≈ IPG.payoff(game, player_id, equilibrium_profile) atol = 1e-5
    end
end

# Covers: best_response on mixed profiles - that it maximizes
# the expectation over the opponent's support.
@testitem "best_response against a mixed profile uses the expected payoff" setup = [IPGFixtures, SCIPOptimizer] begin
    game = get_example_two_player_game()
    x1 = only(IPG.get_player_variables(game.players[1]))
    x2 = only(IPG.get_player_variables(game.players[2]))

    # Player 2 mixes uniformly over x2 = 0 and x2 = 4, so player 1 maximizes
    # -x1^2 + x1 * E[x2] = -x1^2 + 2 * x1 and should respond with x1 = 1.
    mixed = IPG.MixedStrategy(
        2,
        [0.5, 0.5],
        [IPG.PureStrategy(2, Dict(x2 => 0.0)), IPG.PureStrategy(2, Dict(x2 => 4.0))],
    )

    response = IPG.best_response(game, 1, IPG.Strategy[mixed], scip_optimizer)

    @test IPG.value(response, x1) ≈ 1.0 atol = 1e-5
end

# Covers: best_response over binary variables for pure and mixed profiles.
@testitem "best_response on a binary game" setup = [IPGFixtures, SCIPOptimizer] begin
    game = get_rock_paper_scissors_game()
    r1, p1, s1 = IPG.get_player_variables(game.players[1])
    r2, p2, s2 = IPG.get_player_variables(game.players[2])

    pure(r, p, s) = IPG.PureStrategy[IPG.PureStrategy(2, Dict(r2 => r, p2 => p, s2 => s))]
    played(response) = round.((IPG.value(response, r1), IPG.value(response, p1), IPG.value(response, s1)))

    # Paper beats rock, scissors beats paper, rock beats scissors.
    @test played(IPG.best_response(game, 1, pure(1.0, 0.0, 0.0), scip_optimizer)) == (0.0, 1.0, 0.0)
    @test played(IPG.best_response(game, 1, pure(0.0, 1.0, 0.0), scip_optimizer)) == (0.0, 0.0, 1.0)
    @test played(IPG.best_response(game, 1, pure(0.0, 0.0, 1.0), scip_optimizer)) == (1.0, 0.0, 0.0)

    # Against the uniform mixed strategy every pure action ties, so any feasible
    # response is optimal and its expected payoff is zero.
    uniform = IPG.MixedStrategy(
        2,
        [1/3, 1/3, 1/3],
        [only(pure(1.0, 0.0, 0.0)), only(pure(0.0, 1.0, 0.0)), only(pure(0.0, 0.0, 1.0))],
    )
    response = IPG.best_response(game, 1, IPG.Strategy[uniform], scip_optimizer)

    @test sum(IPG.value(response, v) for v in (r1, p1, s1)) ≈ 1.0 atol = 1e-5
    @test IPG.payoff(game, 1, IPG.Strategy[response, uniform]) ≈ 0.0 atol = 1e-5
end

# Covers: best_response on a mixed-integer quadratic problem - a convex quadratic
# in a continuous variable coupled to a binary. Needs MIQP support, which is the
# second reason SCIP is the default optimizer here.
@testitem "best_response on a mixed-integer game" setup = [IPGFixtures, SCIPOptimizer] begin
    game = get_example_three_player_game()
    y1, z1 = IPG.get_player_variables(game.players[1])
    y2, z2 = IPG.get_player_variables(game.players[2])
    y3, z3 = IPG.get_player_variables(game.players[3])

    # Against y3 = 2, z3 = 1, player 1 minimizes y1^2 - 2*y1 - 5*z1 subject to
    # -5*z1 <= y1 <= 5*z1. Taking z1 = 1 frees y1 to reach the unconstrained
    # minimizer y1 = 1, for objective 1 - 2 - 5 = -6; z1 = 0 forces y1 = 0 and
    # gives 0. So the best response is y1 = 1, z1 = 1.
    profile = IPG.PureStrategy[
        IPG.PureStrategy(2, Dict(y2 => 0.0, z2 => 0.0)),
        IPG.PureStrategy(3, Dict(y3 => 2.0, z3 => 1.0)),
    ]

    response = IPG.best_response(game, 1, profile, scip_optimizer)

    @test IPG.value(response, y1) ≈ 1.0 atol = 1e-5
    @test IPG.value(response, z1) ≈ 1.0 atol = 1e-5
    @test IPG.payoff(game, 1, IPG.Strategy[response, profile[1], profile[2]]) ≈ -6.0 atol = 1e-5
end

# Covers: the Union{Int, String} player argument of best_response.
@testitem "best_response accepts a player name" setup = [IPGFixtures, SCIPOptimizer] begin
    game = get_example_two_player_game_with_names()
    x1 = only(IPG.get_player_variables(game.players[1]))
    x2 = only(IPG.get_player_variables(game.players[2]))

    profile = IPG.PureStrategy[IPG.PureStrategy(2, Dict(x2 => 4.0))]

    by_name = IPG.best_response(game, "Player1", profile, scip_optimizer)
    by_id = IPG.best_response(game, 1, profile, scip_optimizer)

    @test by_name.id == by_id.id == 1
    @test IPG.value(by_name, x1) ≈ IPG.value(by_id, x1) atol = 1e-5
    @test_throws ArgumentError IPG.best_response(game, "Nobody", profile, scip_optimizer)
end
