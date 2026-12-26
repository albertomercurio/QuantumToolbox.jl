using Test
using QuantumToolbox

@testset "Steady State" begin
    N = 10
    a = destroy(N)
    a_d = a'
    H = a_d * a + 0.1 * (a + a_d)
    Ht = QobjEvo(H, (p, t) -> 1) # for test throw
    c_ops = [sqrt(0.1) * a]
    e_ops = [a_d * a]
    psi0 = fock(N, 3)
    t_l = LinRange(0, 200, 1000)
    sol_me = mesolve(H, psi0, t_l, c_ops, e_ops = e_ops, progress_bar = Val(false))
    rho_me = sol_me.states[end]

    solver = SteadyStateODESolver()
    ρ_ss = steadystate(H, c_ops, solver = solver)
    @test tracedist(rho_me, ρ_ss) < 1.0e-4

    solver = SteadyStateODESolver(return_details = Val(true))
    ρ_ss, details = steadystate(H, c_ops, solver = solver)
    @test tracedist(rho_me, ρ_ss) < 1.0e-4
    @test details.t_final < t_l[end] # this also double checks whether the above `sol_me` has enough time steps to reach the steady state

    solver = SteadyStateDirectSolver()
    ρ_ss = steadystate(H, c_ops, solver = solver)
    @test tracedist(rho_me, ρ_ss) < 1.0e-4
    @test_throws ArgumentError steadystate(Ht, c_ops, solver = solver)

    solver = SteadyStateLinearSolver()
    ρ_ss = steadystate(H, c_ops, solver = solver)
    @test tracedist(rho_me, ρ_ss) < 1.0e-4
    @test_throws ArgumentError steadystate(Ht, c_ops, solver = solver)

    solver = SteadyStateLinearSolver(; ρ0 = rho_me)
    ρ_ss = steadystate(H, c_ops, solver = solver)
    @test tracedist(rho_me, ρ_ss) < 1.0e-4
    @test_throws ArgumentError steadystate(Ht, c_ops, solver = solver)

    solver = SteadyStateLinearSolver(; ρ0 = rho_me, return_details = Val(true))
    ρ_ss, details = steadystate(H, c_ops, solver = solver)
    @test tracedist(rho_me, ρ_ss) < 1.0e-4
    @test details.stats.niter < 5 # with a good initial guess (ρ0 = rho_me is basically the steady state already), the solver should converge in very few iterations

    solver = SteadyStateEigenSolver()
    ρ_ss = steadystate(H, c_ops, solver = solver)
    @test tracedist(rho_me, ρ_ss) < 1.0e-4
    @test_throws ArgumentError steadystate(Ht, c_ops, solver = solver)

    @testset "Type Inference (steadystate)" begin
        L = liouvillian(H, c_ops)

        solver = SteadyStateODESolver(tmax = t_l[end])
        @inferred steadystate(H, c_ops, solver = solver)
        @inferred steadystate(L, solver = solver)

        solver = SteadyStateODESolver(tmax = t_l[end], return_details = Val(true))
        @inferred steadystate(L, solver = solver)

        solver = SteadyStateDirectSolver()
        @inferred steadystate(H, c_ops, solver = solver)
        @inferred steadystate(L, solver = solver)

        solver = SteadyStateLinearSolver()
        @inferred steadystate(H, c_ops, solver = solver)
        @inferred steadystate(L, solver = solver)

        solver = SteadyStateLinearSolver(; return_details = Val(true))
        @inferred steadystate(L, solver = solver)

        solver = SteadyStateEigenSolver()
        @inferred steadystate(H, c_ops, solver = solver)
        @inferred steadystate(L, solver = solver)

        @inferred steadystate(H, c_ops)
        @inferred steadystate(L)
    end

    H = a_d * a
    H_t = 0.1 * (a + a_d)
    c_ops = [sqrt(0.1) * a]
    e_ops = [a_d * a]
    psi0 = fock(N, 3)
    t_l = LinRange(0, 100 * 2π, 1000)

    coeff(p, t) = sin(t)
    H_td = (H, (H_t, coeff))

    sol_me = mesolve(H_td, psi0, t_l, c_ops, e_ops = e_ops, progress_bar = Val(false))
    ρ_ss1 = steadystate_fourier(H, -1im * 0.5 * H_t, 1im * 0.5 * H_t, 1, c_ops, solver = SteadyStateLinearSolver())[1]
    ρ_ss2 =
        steadystate_fourier(H, -1im * 0.5 * H_t, 1im * 0.5 * H_t, 1, c_ops, solver = SSFloquetEffectiveLiouvillian())

    @test abs(sum(sol_me.expect[1, (end - 100):end]) / 101 - expect(e_ops[1], ρ_ss1)) < 1.0e-3
    @test abs(sum(sol_me.expect[1, (end - 100):end]) / 101 - expect(e_ops[1], ρ_ss2)) < 1.0e-3

    # deprecated warning
    @test_logs (:warn,) steadystate_floquet(H, -1im * 0.5 * H_t, 1im * 0.5 * H_t, 1, c_ops, solver = SteadyStateLinearSolver())

    @testset "Type Inference (steadystate_fourier)" begin
        @inferred steadystate_fourier(
            H,
            -1im * 0.5 * H_t,
            1im * 0.5 * H_t,
            1,
            c_ops,
            solver = SteadyStateLinearSolver(),
        )
        @inferred steadystate_fourier(
            H,
            -1im * 0.5 * H_t,
            1im * 0.5 * H_t,
            1,
            c_ops,
            solver = SSFloquetEffectiveLiouvillian(),
        )
    end
end

@testset "Steady State (block diagonal form)" begin
    # two-photon driven Kerr resonator: H keeps the parity Π = Σₙ (-1)ⁿ |n⟩⟨n|
    N = 6
    a = destroy(N)
    H = -2.0 * a' * a + 0.5 * a'^2 * a^2 + 1.0 * (a^2 + a'^2)
    Π = sum((-1)^n * fock_dm(N, n) for n in 0:(N - 1))

    # weak symmetry (single-photon loss): block 1 holds ρ₊₊ and ρ₋₋, block 2 only the coherences ρ₊₋ and ρ₋₊
    c_ops = [sqrt(0.5) * a]
    bdf = block_diagonal_form(liouvillian(H, c_ops))
    @test length(bdf.blocks) == 2
    @test steadystate(bdf, 1) ≈ steadystate(H, c_ops)
    @test_throws ArgumentError steadystate(bdf, 2)

    # strong symmetry (two-photon loss): blocks 1 to 4 hold ρ₊₊, ρ₋₊, ρ₊₋ and ρ₋₋, and both ρ₊₊ and ρ₋₋ have a steady state
    L = liouvillian(H, [sqrt(0.5) * a^2])
    bdf = block_diagonal_form(L)
    @test length(bdf.blocks) == 4
    ρ_even = steadystate(bdf, 1)
    ρ_odd = steadystate(bdf, 4)
    @test tr(ρ_even) ≈ 1
    @test tr(ρ_odd) ≈ 1
    @test expect(Π, ρ_even) ≈ 1
    @test expect(Π, ρ_odd) ≈ -1
    @test norm(L * mat2vec(ρ_even)) < 1.0e-10
    @test norm(L * mat2vec(ρ_odd)) < 1.0e-10
    @test_throws ArgumentError steadystate(bdf, 2)

    @testset "Type Inference (steadystate with block diagonal form)" begin
        @inferred steadystate(bdf, 1)
    end
end
