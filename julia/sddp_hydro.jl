# SDDP.jl for the generic hydrothermal system of src/rlsddp/system.py (Experiments A and B).
#
# The dispatch block is a transcription of MSPPy's hydro_thermal benchmark, generalized to any number of regions, plants, deficit tiers and directed edges, and
# laid out in exactly the column order of system.System so Python scores SDDP's dispatch with the same evaluator.
#
# Usage:
#   julia --project=julia julia/sddp_hydro.jl run    <input.json> <out.json>
#   julia --project=julia julia/sddp_hydro.jl checkpoints <input.json> <out.json>   (input adds "checkpoints")
#   julia --project=julia julia/sddp_hydro.jl stage  <cases.json> <out.json>
#   julia --project=julia julia/sddp_hydro.jl msppy3 <msppy3.json> <out.json>
#
# input.json: {system, mode: "informed" | "independent", iterations, time_limit, seed, sim_paths,
#              transitions: [[p_init], P, P, ...] (informed), support: [t][z] -> {points, probs} (informed)
#              or [t] -> {points, probs} (independent), scenarios: {name: {inflow [n][T][R], z [n][T]}}}
#
# Value-function convention: SDDP.jl's node (t, z) is entered after the regime z_t is known but before the inflow
# noise i_t is drawn; the subproblem is solved after i_t is revealed. Hence the cut function at node (t, z)
# approximates E[V_{t+1}(v', z', i') | z_t = z] as a function of v' = v_{t+1}: a post-decision value, conditioned
# on z_t, which is exactly the continuation term of the decision-stage Bellman equation.

using SDDP, HiGHS, JuMP, JSON, Random, Statistics, Printf

fvec(x) = Float64.(x)

struct Sys
    R::Int; nodes::Int; K::Int; J::Int; E::Int; T::Int; month0::Int
    vmax::Vector{Float64}; hmax::Vector{Float64}; v0::Vector{Float64}; spill::Float64
    preg::Vector{Int}; plb::Vector{Float64}; pub::Vector{Float64}; pc::Vector{Float64}
    depth::Vector{Union{Nothing, Float64}}; dc::Vector{Float64}
    edges::Vector{Tuple{Int, Int}}; ecap::Vector{Float64}; ec::Vector{Float64}
    demand::Matrix{Float64}; cterm::Vector{Float64}
end

function Sys(d)
    R = length(d["regions"])
    Sys(R, Int(d["n_nodes"]), length(d["plant_cost"]), length(d["deficit_cost"]), length(d["edges"]), Int(d["T"]),
        Int(get(d, "month0", 0)), fvec(d["v_max"]), fvec(d["h_max"]), fvec(d["v0"]), Float64(d["spill_cost"]),
        Int.(d["plant_region"]) .+ 1, fvec(d["plant_lb"]), fvec(d["plant_ub"]), fvec(d["plant_cost"]),
        Union{Nothing, Float64}[x === nothing ? nothing : Float64(x) for x in d["deficit_depth"]], fvec(d["deficit_cost"]),
        [(Int(e[1]) + 1, Int(e[2]) + 1) for e in d["edges"]], fvec(d["edge_cap"]), fvec(d["edge_cost"]),
        reduce(vcat, [permutedims(fvec(r)) for r in d["demand"]]), fvec(d["c_terminal"]))
end

month(S::Sys, t) = mod(S.month0 + t - 1, 12) + 1                   # 1-based month of 1-based stage t
shift(S::Sys) = sum(S.cterm .* S.vmax)

"""Rescaled copy for numerics: energy x ES (e.g. MWmonth -> GWmonth with ES = 1e-3), objective x OS. A cost
coefficient per unit energy becomes c * OS / ES. Every output is converted back to the original units."""
scaled(S::Sys, ES, OS) = Sys(S.R, S.nodes, S.K, S.J, S.E, S.T, S.month0, S.vmax .* ES, S.hmax .* ES, S.v0 .* ES,
                             S.spill * OS / ES, S.preg, S.plb .* ES, S.pub .* ES, S.pc .* (OS / ES), S.depth,
                             S.dc .* (OS / ES), S.edges, S.ecap .* ES, S.ec .* (OS / ES), S.demand .* ES,
                             S.cterm .* (OS / ES))

"""Stage-t block in model m. v_in, inflow: vectors of numbers or variables. Returns (x, phys_cost) where x lists
the variables in system.System's column order (v_out, h, q, g, l[r,j], f, dp, dm) and phys_cost excludes the
target-deviation price lam*(dp+dm), which is added only if lam > 0 (RL stage LP)."""
function add_block!(m, S::Sys, t, v_in, inflow; u = nothing, lam = 0.0)
    d = S.demand[month(S, t), :]
    v_out = @variable(m, [r = 1:S.R], lower_bound = 0, upper_bound = S.vmax[r])
    h = @variable(m, [r = 1:S.R], lower_bound = 0, upper_bound = S.hmax[r])
    q = @variable(m, [r = 1:S.R], lower_bound = 0)
    g = @variable(m, [k = 1:S.K], lower_bound = S.plb[k], upper_bound = S.pub[k])
    l = @variable(m, [r = 1:S.R, j = 1:S.J], lower_bound = 0)
    for r in 1:S.R, j in 1:S.J
        S.depth[j] === nothing || set_upper_bound(l[r, j], S.depth[j] * d[r])
    end
    f = @variable(m, [e = 1:S.E], lower_bound = 0, upper_bound = S.ecap[e])
    dp = @variable(m, [r = 1:S.R], lower_bound = 0)
    dm = @variable(m, [r = 1:S.R], lower_bound = 0)
    for r in 1:S.R
        @constraint(m, v_out[r] + h[r] + q[r] == v_in[r] + inflow[r])
    end
    for n in 1:S.nodes
        flow = sum((f[e] for e in 1:S.E if S.edges[e][2] == n); init = 0.0) -
               sum((f[e] for e in 1:S.E if S.edges[e][1] == n); init = 0.0)
        if n <= S.R
            @constraint(m, h[n] + sum((g[k] for k in 1:S.K if S.preg[k] == n); init = 0.0) + sum(l[n, :]) + flow == d[n])
        else
            @constraint(m, flow == 0)
        end
    end
    if u === nothing
        @constraint(m, [r = 1:S.R], dp[r] == 0)
        @constraint(m, [r = 1:S.R], dm[r] == 0)
    else
        @constraint(m, [r = 1:S.R], v_out[r] - dp[r] + dm[r] == u[r])
    end
    cost = @expression(m, sum(S.pc[k] * g[k] for k in 1:S.K) + sum(S.dc[j] * l[r, j] for r in 1:S.R, j in 1:S.J) +
                          S.spill * sum(q) + sum((S.ec[e] * f[e] for e in 1:S.E); init = 0.0))
    x = vcat(v_out, h, q, g, vec(permutedims(l)), f, dp, dm)        # l ordered [r, j] as in Python
    return x, cost, (lam > 0 ? @expression(m, lam * (sum(dp) + sum(dm))) : 0.0)
end

# ----------------------------------------------------------------------------- run: train + simulate

function build(S::Sys, inp, ES)
    # The terminal term -c'v_{T+1} is written as c'(V_max - v_{T+1}) - c'V_max: the constant SHIFT = c'V_max is
    # dropped inside SDDP (every stage objective is then >= 0, so 0 is a valid lower bound) and subtracted from every
    # reported bound and objective. A first version used lower_bound = -c'V_max with the raw term; on Experiment B
    # HiGHS then returned primal-infeasible points (large-coefficient warning), so the shift is used for A and B.
    lb = 0.0
    hopts = [k => v for (k, v) in get(inp, "highs_options", Dict{String, Any}())]
    opt = optimizer_with_attributes(HiGHS.Optimizer, hopts...)
    function sub!(sp, t, support)
        @variable(sp, 0 <= v[r = 1:S.R] <= S.vmax[r], SDDP.State, initial_value = S.v0[r])
        @variable(sp, inflow[1:S.R])
        x, cost, _ = add_block!(sp, S, t, [v[r].in for r in 1:S.R], inflow)
        @constraint(sp, [r = 1:S.R], v[r].out == x[r])
        object_dictionary(sp)[:xvec] = x
        object_dictionary(sp)[:opcost] = cost
        if t == S.T
            @stageobjective(sp, cost + sum(S.cterm[r] * (S.vmax[r] - v[r].out) for r in 1:S.R))
        else
            @stageobjective(sp, cost)
        end
        pts = [fvec(p) .* ES for p in support["points"]]
        SDDP.parameterize(sp, pts, fvec(support["probs"])) do w
            JuMP.fix.(inflow, w)
        end
    end
    if inp["mode"] == "informed"
        tm = [reduce(vcat, [permutedims(fvec(r)) for r in M]) for M in inp["transitions"]]
        return SDDP.MarkovianPolicyGraph(; transition_matrices = tm, sense = :Min, lower_bound = lb,
                                         optimizer = opt) do sp, node
            t, z = node
            sub!(sp, t, inp["support"][t][z])
        end
    else
        return SDDP.LinearPolicyGraph(; stages = S.T, sense = :Min, lower_bound = lb,
                                      optimizer = opt) do sp, t
            sub!(sp, t, inp["support"][t])
        end
    end
end

function simulate_paths(model, S, inp, scen, ES, OS, S0)
    infl, zz = scen["inflow"], scen["z"]
    n = length(infl)
    X = Vector{Any}(undef, n)
    obj = zeros(n)
    rec = Dict{Symbol, Function}(:x => sp -> value.(object_dictionary(sp)[:xvec]))
    t0 = time()
    for p in 1:n
        if inp["mode"] == "informed"
            hist = [((t, Int(zz[p][t]) + 1), fvec(infl[p][t]) .* ES) for t in 1:S.T]
        else
            hist = [(t, fvec(infl[p][t]) .* ES) for t in 1:S.T]
        end
        sim = SDDP.simulate(model, 1; custom_recorders = rec, sampling_scheme = SDDP.Historical(hist))[1]
        X[p] = [s[:x] ./ ES for s in sim]
        obj[p] = sum(s[:stage_objective] for s in sim) / OS - shift(S0)
    end
    return X, obj, time() - t0
end

function run(inp_path, out_path)
    inp = JSON.parsefile(inp_path)
    S0 = Sys(inp["system"])
    ES, OS = Float64(get(inp, "energy_scale", 1.0)), Float64(get(inp, "objective_scale", 1.0))
    S = scaled(S0, ES, OS)
    Random.seed!(Int(inp["seed"]))
    model = build(S, inp, ES)
    t0 = time()
    SDDP.train(model; iteration_limit = Int(inp["iterations"]), time_limit = Float64(inp["time_limit"]),
               print_level = 0, log_frequency = 1)
    train_s = time() - t0
    SDDP.write_cuts_to_file(model, out_path * ".cuts.json")             # policy saved for re-simulation
    log = model.most_recent_training_results.log
    status = string(model.most_recent_training_results.status)
    # statistical estimate of the policy's expected cost under SDDP's own model (in-model Monte Carlo)
    Random.seed!(Int(inp["seed"]) + 1)
    sims = SDDP.simulate(model, Int(inp["sim_paths"]))
    vals = [sum(s[:stage_objective] for s in sim) / OS - shift(S0) for sim in sims]
    out = Dict{String, Any}(
        "mode" => inp["mode"], "iterations" => length(log), "status" => status, "train_seconds" => train_s,
        "bound" => SDDP.calculate_bound(model) / OS - shift(S0), "bounds" => [r.bound / OS - shift(S0) for r in log],
        "sim_values" => [r.simulation_value / OS - shift(S0) for r in log], "times" => [r.time for r in log],
        "lower_bound_used" => 0.0, "objective_shift" => shift(S0), "energy_scale" => ES, "objective_scale" => OS,
        "inmodel_mean" => mean(vals), "inmodel_se" => std(vals) / sqrt(length(vals)), "inmodel_n" => length(vals),
        "threads" => Threads.nthreads(), "julia" => string(VERSION))
    for (name, scen) in inp["scenarios"]
        X, obj, secs = simulate_paths(model, S, inp, scen, ES, OS, S0)
        # raw Float64, column-major [ncol, T, n] == C-order [n, T, ncol] for numpy
        A = Array{Float64}(undef, length(X[1][1]), S.T, length(X))
        for p in eachindex(X), t in 1:S.T
            A[:, t, p] .= X[p][t]
        end
        file = out_path * "." * name * ".bin"
        open(file, "w") do io
            write(io, A)
        end
        out["sim_" * name] = Dict("file" => file, "shape" => [length(X), S.T, size(A, 1)], "objective" => obj,
                                  "seconds" => secs)
    end
    open(out_path, "w") do io
        JSON.print(io, out)
    end
    @printf("%s: %d iterations (%s), bound %.6g, in-model %.6g +- %.2g, %.1f s\n", inp["mode"], length(log), status,
            out["bound"], out["inmodel_mean"], 1.96 * out["inmodel_se"], train_s)
end

# ----------------------------------------------------------------------------- checkpoints: convergence in time
"""Same model and seed as `run`, trained in chunks. After each checkpoint iteration count, record the bound and the
cumulative training time, and simulate every scenario set (the validation paths) with the policy as it stands.
A throwaway 1-iteration model is trained first so that Julia's compilation time is measured separately and not
charged to the first checkpoint."""
function checkpoints(inp_path, out_path)
    inp = JSON.parsefile(inp_path)
    S0 = Sys(inp["system"])
    ES, OS = Float64(get(inp, "energy_scale", 1.0)), Float64(get(inp, "objective_scale", 1.0))
    S = scaled(S0, ES, OS)
    tc = time()
    warm = build(S, inp, ES)
    SDDP.train(warm; iteration_limit = 1, print_level = 0)
    for (_, scen) in inp["scenarios"]
        sub = Dict("inflow" => scen["inflow"][1:1], "z" => scen["z"][1:1])
        simulate_paths(warm, S, inp, sub, ES, OS, S0)
    end
    compile_s = time() - tc
    Random.seed!(Int(inp["seed"]))
    model = build(S, inp, ES)
    done, train_s = 0, 0.0
    rows = Any[]
    for ck in Int.(inp["checkpoints"])
        t0 = time()
        SDDP.train(model; iteration_limit = ck - done, print_level = 0)
        train_s += time() - t0
        done = ck
        row = Dict{String, Any}("iteration" => ck, "train_seconds" => train_s,
                                "bound" => SDDP.calculate_bound(model) / OS - shift(S0))
        for (name, scen) in inp["scenarios"]
            X, obj, secs = simulate_paths(model, S, inp, scen, ES, OS, S0)
            A = Array{Float64}(undef, length(X[1][1]), S.T, length(X))
            for p in eachindex(X), t in 1:S.T
                A[:, t, p] .= X[p][t]
            end
            file = out_path * "." * name * "." * string(ck) * ".bin"
            open(file, "w") do io
                write(io, A)
            end
            row["sim_" * name] = Dict("file" => file, "shape" => [length(X), S.T, size(A, 1)],
                                      "objective" => obj, "seconds" => secs)
        end
        push!(rows, row)
        @printf("%s: %d iterations, bound %.6g, %.1f s\n", inp["mode"], ck, row["bound"], train_s)
    end
    open(out_path, "w") do io
        JSON.print(io, Dict("mode" => inp["mode"], "compile_seconds" => compile_s, "checkpoints" => rows,
                            "threads" => Threads.nthreads(), "julia" => string(VERSION)))
    end
end
# ----------------------------------------------------------------------------- stage: Python cross-check

function stage(cases_path, out_path)
    inp = JSON.parsefile(cases_path)
    S = Sys(inp["system"])
    res = Any[]
    for c in inp["cases"]
        m = Model(HiGHS.Optimizer)
        set_silent(m)
        x, cost, pen = add_block!(m, S, Int(c["t"]) + 1, fvec(c["v_in"]), fvec(c["inflow"]);
                                  u = fvec(c["u"]), lam = Float64(c["lam"]))
        @objective(m, Min, cost + pen)
        optimize!(m)
        push!(res, Dict("status" => string(JuMP.termination_status(m)), "objective" => JuMP.objective_value(m),
                        "phys_cost" => value(cost), "x" => value.(x)))
    end
    open(out_path, "w") do io
        JSON.print(io, res)
    end
end

# ----------------------------------------------------------------------------- msppy3: reused-data check

"""3-stage reused-data check: MSPPy's notebook optimum is 782,309.19 (discount 0.9906, stage-1
inflow fixed, stages 2-3 = the historical years, joint across regions). Compared with SDDP.jl's converged bound."""
function msppy3(path, out_path)
    Random.seed!(1)
    inp = JSON.parsefile(path)
    S = Sys(inp["system"])
    hist = inp["hist_scenarios"]
    disc = Float64(inp["discount"])
    graph = SDDP.Graph(0)
    for t in 1:3
        SDDP.add_node(graph, t)
    end
    SDDP.add_edge(graph, 0 => 1, 1.0)
    SDDP.add_edge(graph, 1 => 2, disc)
    SDDP.add_edge(graph, 2 => 3, disc)
    model = SDDP.PolicyGraph(graph; sense = :Min, lower_bound = 0.0, optimizer = HiGHS.Optimizer) do sp, t
        @variable(sp, 0 <= v[r = 1:S.R] <= S.vmax[r], SDDP.State, initial_value = S.v0[r])
        @variable(sp, inflow[1:S.R])
        x, cost, _ = add_block!(sp, S, t, [v[r].in for r in 1:S.R], inflow)
        @constraint(sp, [r = 1:S.R], v[r].out == x[r])
        @stageobjective(sp, cost)
        if t == 1
            JuMP.fix.(inflow, fvec(inp["inflow0"]))
        else
            SDDP.parameterize(sp, [fvec(w) for w in hist[t - 1]]) do w
                JuMP.fix.(inflow, w)
            end
        end
    end
    # The deterministic equivalent (82 x 82 leaves) is slow to build here; for a 3-stage convex problem with
    # finitely many scenarios SDDP's lower bound converges to the same optimum, so the check uses the bound.
    t0 = time()
    SDDP.train(model; iteration_limit = Int(get(inp, "iterations", 500)), print_level = 0)
    v = SDDP.calculate_bound(model)
    open(out_path, "w") do io
        JSON.print(io, Dict("sddp_bound" => v, "iterations" => Int(get(inp, "iterations", 500)),
                            "seconds" => time() - t0, "msppy" => 782309.1877977113))
    end
    @printf("3-stage check: SDDP bound %.4f (MSPPy 782309.1878)\n", v)
end

# Run as a script only.
if abspath(PROGRAM_FILE) == @__FILE__
    MODE = ARGS[1]
    if MODE == "run"
        run(ARGS[2], ARGS[3])
    elseif MODE == "checkpoints"
        checkpoints(ARGS[2], ARGS[3])
    elseif MODE == "stage"
        stage(ARGS[2], ARGS[3])
    elseif MODE == "msppy3"
        msppy3(ARGS[2], ARGS[3])
    else
        error("unknown mode $MODE")
    end
end
