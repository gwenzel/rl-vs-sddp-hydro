# Batch Learning SDDP (BL-SDDP; Ávila, Papavasiliou and Löhndorf, IEEE TPWRS 39(1), 2024) on the SDDP.jl models of
# Experiments A and B (sddp_hydro.jl), against plain SDDP.jl on the same model, seed and clock.
#
# BL-SDDP (the paper's Algorithm 3): run ordinary SDDP iterations and keep every forward trajectory (its trial points)
# in a replay memory. Every `period` iterations, apply experience replay to the whole memory (the paper's "full
# batch", F): for t = T-1, ..., 1, add a cut at stage t at every stored trial point, using the stage-(t+1) cuts that
# this same sweep has just refined. Old trial points thus get cuts computed from the improved later-stage value
# functions, which is the paper's argument for faster convergence of the bound.
#
# Implementation: a forward-pass plugin. Before each forward pass it checks whether a replay is due and, if so, runs
# it with SDDP.jl's own backward-pass routines (solve_all_children, refine_bellman_function and the cut sharing
# between nodes of the same stage, copied from SDDP.jl 1.15.0's backward_pass); then it runs SDDP.jl's default
# forward pass and stores the trajectory. With period = 0 it never replays, so the run is plain SDDP.jl, identical
# to sddp_hydro.jl's `checkpoints` mode for the same seed. Replay time is part of the training time.
#
# Schedules: "every" replays after period, 2 period, 3 period, ... iterations (the paper: every 5 iterations of 20
# forward samples, i.e. every 100 trial trajectories); "doubling" replays after period, 2 period, 4 period, ...
# iterations (our variant: total replay work stays below twice the memory size).
#
# Usage: julia --project=julia julia/bl_sddp.jl <input.json> <out.json>
# input.json = the convergence experiment's input (sddp_hydro.jl checkpoints mode) plus
#   period (Int, 0 = plain SDDP), schedule ("every" | "doubling"), seed, time_budget (seconds of training; no new
#   checkpoint chunk starts after it).

include(joinpath(@__DIR__, "sddp_hydro.jl"))

mutable struct BLForwardPass <: SDDP.AbstractForwardPass
    period::Int
    schedule::String
    memory::Vector{Any}            # (scenario_path, sampled_states) per stored forward pass
    count::Int                     # forward passes done
    next_replay::Int
    replays::Int
    replay_seconds::Float64
    replayed_points::Int           # (trajectory, stage) pairs at which replay added a cut
end

BLForwardPass(period, schedule) = BLForwardPass(period, schedule, Any[], 0, period, 0, 0.0, 0)

"""Add a cut at node (t, z) of `path` at outgoing state `state`: the body of SDDP.jl 1.15.0's backward_pass for one
index of a trajectory without belief or objective states, including cut sharing with the other nodes of the stage."""
function refine_at!(model::SDDP.PolicyGraph{T}, options, path, state, index) where {T}
    node_index, _ = path[index]
    node = model[node_index]
    length(node.children) == 0 && return false
    items = SDDP.BackwardPassItems(T, SDDP.Noise)
    SDDP.solve_all_children(model, node, items, 1.0, nothing, nothing, state, options.backward_sampling_scheme,
                            path[1:index], options.duality_handler, options)
    SDDP.refine_bellman_function(model, node, node.bellman_function, options.risk_measures[node_index], state,
                                 items.duals, items.supports, items.probability, items.objectives)
    if options.refine_at_similar_nodes
        for other_index in options.similar_children[node_index]
            p = similar(items.probability)
            other = model[other_index]
            @assert isempty(setdiff(Set(c.term for c in other.children), Set(items.nodes)))
            for (i, child_index) in enumerate(items.nodes)
                p[i] = get(options.Φ, (other_index, child_index), 0.0) * items.supports[i].probability
            end
            SDDP.refine_bellman_function(model, other, other.bellman_function, options.risk_measures[other_index],
                                         state, items.duals, items.supports, p, items.objectives)
        end
    end
    return true
end

"""Full-batch experience replay: stage by stage from the last to the first, a cut at every stored trial point."""
function replay!(model, options, pass::BLForwardPass)
    t0 = time()
    L = maximum(length(m[1]) for m in pass.memory)
    for index in L:-1:1
        for (path, states) in pass.memory
            index <= length(path) || continue
            pass.replayed_points += refine_at!(model, options, path, states[index], index)
        end
    end
    pass.replays += 1
    pass.replay_seconds += time() - t0
end

function SDDP.forward_pass(model::SDDP.PolicyGraph{T}, options::SDDP.Options, pass::BLForwardPass) where {T}
    if pass.period > 0 && pass.count == pass.next_replay
        replay!(model, options, pass)
        pass.next_replay = pass.schedule == "doubling" ? 2 * pass.count : pass.count + pass.period
    end
    traj = SDDP.forward_pass(model, options, SDDP.DefaultForwardPass())
    pass.count += 1
    push!(pass.memory, (copy(traj.scenario_path), [copy(s) for s in traj.sampled_states]))
    return traj
end

function bl_run(inp_path, out_path)
    inp = JSON.parsefile(inp_path)
    S0 = Sys(inp["system"])
    ES, OS = Float64(get(inp, "energy_scale", 1.0)), Float64(get(inp, "objective_scale", 1.0))
    S = scaled(S0, ES, OS)
    period, schedule = Int(inp["period"]), String(inp["schedule"])
    budget = Float64(inp["time_budget"])
    # compile everything (training, replay, simulation) on a throwaway model, not charged to the curve
    tc = time()
    warm = build(S, inp, ES)
    SDDP.train(warm; iteration_limit = 3, print_level = 0, forward_pass = BLForwardPass(1, "every"))
    for (_, scen) in inp["scenarios"]
        simulate_paths(warm, S, inp, Dict("inflow" => scen["inflow"][1:1], "z" => scen["z"][1:1]), ES, OS, S0)
    end
    compile_s = time() - tc

    Random.seed!(Int(inp["seed"]))
    model = build(S, inp, ES)
    pass = BLForwardPass(period, schedule)
    done, train_s = 0, 0.0
    rows, trace = Any[], Any[]
    for ck in Int.(inp["checkpoints"])
        train_s >= budget && break
        t0 = time()
        # the time limit is checked after each iteration, so a run can overshoot the budget by one iteration
        SDDP.train(model; iteration_limit = ck - done, time_limit = budget - train_s, print_level = 0,
                   forward_pass = pass, add_to_existing_cuts = done > 0)
        log = model.most_recent_training_results.log
        for r in log                                         # per-iteration bound on the cumulative clock
            push!(trace, [done + r.iteration, train_s + r.time, r.bound / OS - shift(S0)])
        end
        train_s += time() - t0
        done += length(log)
        row = Dict{String, Any}("iteration" => done, "train_seconds" => train_s,
                                "bound" => SDDP.calculate_bound(model) / OS - shift(S0),
                                "replays" => pass.replays, "replay_seconds" => pass.replay_seconds,
                                "replayed_points" => pass.replayed_points, "memory" => length(pass.memory),
                                "lp_solves" => model.ext[:total_solves])
        for (name, scen) in inp["scenarios"]
            X, obj, secs = simulate_paths(model, S, inp, scen, ES, OS, S0)
            A = Array{Float64}(undef, length(X[1][1]), S.T, length(X))
            for p in eachindex(X), t in 1:S.T
                A[:, t, p] .= X[p][t]
            end
            file = out_path * "." * name * "." * string(done) * ".bin"
            open(file, "w") do io
                write(io, A)
            end
            row["sim_" * name] = Dict("file" => file, "shape" => [length(X), S.T, size(A, 1)],
                                      "objective" => obj, "seconds" => secs)
        end
        push!(rows, row)
        @printf("period %d %s seed %d: %d iterations, bound %.8g, %d replays (%.1f s), %.1f s\n", period, schedule,
                inp["seed"], done, row["bound"], pass.replays, pass.replay_seconds, train_s)
    end
    open(out_path, "w") do io
        JSON.print(io, Dict("period" => period, "schedule" => schedule, "seed" => inp["seed"],
                            "compile_seconds" => compile_s, "checkpoints" => rows, "trace" => trace,
                            "threads" => Threads.nthreads(), "julia" => string(VERSION)))
    end
end

bl_run(ARGS[1], ARGS[2])
