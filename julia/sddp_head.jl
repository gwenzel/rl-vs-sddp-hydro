# SDDP.jl for Experiment C: convex models of the head effect (src/rlsddp/head.py). Markovian graph over the regime.
# Each model replaces hydro energy eta(v) h by a concave function: constant efficiency (key "eta"), or alpha times the
# concave envelope on [0, V] x [0, H] (keys "a", "alpha"). Usage: sddp_head.jl in.json out.json
# Output per model: lower bound and, per node (t, z), the cuts (intercept, slope) on V_{t+1}(v') given z_t = z.
# As in sddp_hydro.jl the terminal value -c v is written c (V - v), so 0 is a valid lower bound; the constant c V is
# subtracted from the reported bound. It does not affect the cuts' argmin.
using SDDP, HiGHS, JuMP, JSON, Random, Printf

function train(inp, m)
    V, H, G, d, cg, cl, ct = (Float64(inp[k]) for k in ("V", "H", "G", "d", "cg", "cl", "ct"))
    P = reduce(vcat, [permutedims(Float64.(r)) for r in inp["P"]])
    T = Int(inp["T"])
    tm = vcat([reshape(Float64.(inp["p_init"]), 1, 2)], [P for _ in 2:T])
    Random.seed!(Int(inp["seed"]))
    model = SDDP.MarkovianPolicyGraph(; transition_matrices = tm, sense = :Min, lower_bound = 0.0,
                                      optimizer = HiGHS.Optimizer) do sp, node
        t, z = node
        @variable(sp, 0 <= v <= V, SDDP.State, initial_value = Float64(inp["v0"]))
        @variable(sp, 0 <= h <= H)
        @variable(sp, q >= 0)
        @variable(sp, 0 <= g <= G)
        @variable(sp, l >= 0)
        @variable(sp, e >= 0)
        @variable(sp, w)
        @constraint(sp, v.out + h + q == v.in + w)
        @constraint(sp, e + g + l == d)
        if haskey(m, "eta")
            @constraint(sp, e <= Float64(m["eta"]) * h)
        else
            a, al = Float64(m["a"]), Float64(m["alpha"])
            @constraint(sp, e <= al * (1 + a) * h)
            @constraint(sp, e <= al * ((1 - a) * h + H * 2a * v.in / V))
        end
        c = cg * g + cl * l
        if t == T
            @stageobjective(sp, c + ct * (V - v.out))
        else
            @stageobjective(sp, c)
        end
        SDDP.parameterize(sp, Float64.(inp["points"][z]), Float64.(inp["probs"][z])) do x
            JuMP.fix(w, x)
        end
    end
    t0 = time()
    SDDP.train(model; iteration_limit = Int(inp["iterations"]), print_level = 0)
    secs = time() - t0
    f = tempname()
    SDDP.write_cuts_to_file(model, f)
    cuts = [[Any[] for z in 1:2] for t in 1:T]
    for n in JSON.parsefile(f)
        tz = parse.(Int, split(strip(n["node"], ['(', ')']), ","))
        for c in n["single_cuts"]
            # the file's "intercept" is the cut's height at its sampled state c["state"], not at v = 0
            b = c["coefficients"]["v"]
            push!(cuts[tz[1]][tz[2]], [c["intercept"] - b * c["state"]["v"], b])
        end
    end
    return Dict("bound" => SDDP.calculate_bound(model) - ct * V, "cuts" => cuts, "train_seconds" => secs)
end

inp = JSON.parsefile(ARGS[1])
out = Any[]
for m in inp["models"]
    r = train(inp, m)
    push!(out, merge(m, r))
    @printf("%s bound %.4f (%.1f s)\n", JSON.json(m), r["bound"], r["train_seconds"])
    flush(stdout)
end
open(io -> JSON.print(io, out), ARGS[2], "w")
