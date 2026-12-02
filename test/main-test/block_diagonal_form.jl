using Test
using QuantumToolbox

@testset "Block Diagonal Form" begin
    # Block Diagonal Form
    N = 20
    Δ = 0
    G = 5
    tg = 0
    θ = atan(tg)
    U = sin(θ)
    κ2 = cos(θ)
    κϕ = 1.0e-3
    nth = 0.0

    a = destroy(N)
    ad = create(N)
    H = -Δ * ad * a + G / 2 * (ad^2 + a^2) + U / 2 * (ad^2 * a^2)
    c_ops = [√(κ2) * a^2, √(κϕ) * ad * a]
    L = liouvillian(H, c_ops)

    bdf = block_diagonal_form(L)
    L_bd = bdf.B
    block_sizes = bdf.block_sizes
    blocks = bdf.blocks

    @test size(L_bd) == size(L)
    @test length(block_sizes) == 4
    @test length(blocks) == 4
    @test sum(block_sizes .== 100) == 4

    @testset "Type Inference (block_diagonal_form)" begin
        @inferred block_diagonal_form(L)
    end
end

@testset "Block Diagonal Form (QobjEvo)" begin
    # Landau-Zener sweep in the Jaynes-Cummings model: blocks with a fixed number of excitations
    N = 4
    g = 0.5
    a = tensor(destroy(N), qeye(2))
    σm = tensor(qeye(N), sigmam())
    σz = tensor(qeye(N), sigmaz())
    Δ(p, t) = p * t
    H = QobjEvo(g * (a' * σm + a * σm')) + QobjEvo(σz / 2, Δ)
    L = liouvillian(H, [QobjEvo(a, Δ), σm])

    p = 0.3
    ts = (0.0, 0.7, 2.1)
    for A in (H, H', L)
        bdf = block_diagonal_form(A)
        @test bdf.B isa QuantumObjectEvolution
        @test bdf.P isa QuantumObject
        @test all(blk -> blk isa QuantumObjectEvolution, bdf.blocks)
        @test sum(bdf.block_sizes) == size(A, 1)
        for t in ts
            B_t = bdf.B(p, t)
            @test B_t.data ≈ bdf.P.data * A(p, t).data * bdf.P.data'
            @test all(bdf.blocks[k](p, t) ≈ direct_component(B_t, k, k) for k in eachindex(bdf.blocks))
        end
        @test bdf.block_sizes == block_diagonal_form(A(p, 0.7)).block_sizes
    end

    @test sort(block_diagonal_form(H).block_sizes) == [1, 1, 2, 2, 2]

    bdf_H2 = block_diagonal_form(H * H)
    @test bdf_H2.block_sizes == block_diagonal_form(H).block_sizes
    @test bdf_H2.B(p, 0.7).data ≈ bdf_H2.P.data * (H * H)(p, 0.7).data * bdf_H2.P.data'
    @test length(block_diagonal_form((H * H)(p, 0.7)).block_sizes) == 2N

    σx = sigmax()
    H_c = QobjEvo(σx) + QobjEvo(σx, (p, t) -> -t)
    @test block_diagonal_form(H_c).block_sizes == [2]
    @test block_diagonal_form(H_c(nothing, 1.0)).block_sizes == [1, 1]
end
