#=
Direct sums of quantum objects, which live in (or act on) a `SumSpace`.
=#

export direct_sum, direct_component, set_direct_component

@doc raw"""
    direct_sum(A₁, A₂, ...)
    A₁ ⊕ A₂

Return the direct sum of spaces, or of [`QuantumObject`](@ref)s of the same type:
- spaces: the [`SumSpace`](@ref) of them;
- [`Ket`](@ref)s (or [`OperatorKet`](@ref)s): the vector made of the given ones, one after the other;
- [`Operator`](@ref)s (or [`SuperOperator`](@ref)s): the block-diagonal matrix made of the given ones.
- Numbers: 1-dimensional objects of the same type as the others (only numbers give an [`Operator`](@ref)).

The direct sum is associative, so a direct sum of direct sums is flattened, as [`kron`](@ref) does for the tensor products: `A₁ ⊕ A₂ ⊕ A₃` is the same as `direct_sum(A₁, A₂, A₃)`.

`⊕` (`\oplus` + `<tab>`) is a synonym of `direct_sum`. See also [`direct_component`](@ref).

# Examples

```jldoctest
julia> H = sigmaz() ⊕ qeye(3) ⊕ sigmax();

julia> H.dimensions
Dimensions(SumSpace(Space(2), Space(3), Space(2)), SumSpace(Space(2), Space(3), Space(2)))

julia> ψ = basis(2, 0) ⊕ basis(3, 1);

julia> direct_component(ψ, 2) == basis(3, 1)
true
```
"""
direct_sum(s::AbstractSpace) = s isa SumSpace ? s : SumSpace(s)
direct_sum(s::AbstractSpace, ss::AbstractSpace...) = SumSpace(direct_sum(s).spaces..., direct_sum(ss...).spaces...)

function direct_sum(A::Number, Bs::Number...)
    S = SumSpace(map(x -> Space(1), (A, Bs...))...)
    return QuantumObject(spdiagm([A, Bs...]), Operator(), Dimensions(S, S))
end

function direct_sum(A::Union{QuantumObject{T}, Number}, Bs::Union{QuantumObject{T}, Number}...) where {T <: Union{Ket, OperatorKet}}
    to = direct_sum(map(v -> v isa Number ? Space(1) : v.dimensions.to, (A, Bs...))...)
    return QuantumObject(vcat(map(v -> v isa Number ? v : v.data, (A, Bs...))...), T(), to)
end
direct_sum(A::Union{QuantumObject{T}, Number}, Bs::Union{QuantumObject{T}, Number}...) where {T <: Union{Bra, OperatorBra}} = direct_sum(map(adjoint, (A, Bs...))...)'

function direct_sum(A::Union{QuantumObject{T}, Number}, Bs::Union{QuantumObject{T}, Number}...) where {T <: Union{Operator, SuperOperator}}
    to = direct_sum(map(x -> x isa Number ? Space(1) : x.dimensions.to, (A, Bs...))...)
    from = direct_sum(map(x -> x isa Number ? Space(1) : x.dimensions.from, (A, Bs...))...)
    return QuantumObject(blockdiag(map(x -> x isa Number ? sparse([x;;]) : sparse(x.data), (A, Bs...))...), T(), Dimensions(to, from))
end

@doc raw"""
    direct_sum(S::SumSpace, k => v, ...)

Return the vector of the [`SumSpace`](@ref) `S` that is equal to the [`Ket`](@ref) (or [`OperatorKet`](@ref)) `v` from the `k`-th component on, and which is zero in the components that are not given.

The space of `v` can be the `k`-th summand of `S`, or the direct sum of some consecutive summands of `S` from the `k`-th on. For example, `v` can be an eigenvector of a block returned by [`block_diagonal_form`](@ref QuantumToolbox.block_diagonal_form).
"""
# (at least one component, otherwise `direct_sum(S)` would be the direct sum of a single space)
function direct_sum(S::SumSpace, c1::Pair{Int, <:QuantumObject}, cs::Pair{Int, <:QuantumObject}...)
    components = (c1, cs...)
    data = zeros(promote_type(map(c -> eltype(c.second), components)...), get_size(S))
    for (k, v) in components
        _check_component(S, k, v.dimensions.to)
        offset = first(_summand_range(S, k)) - 1
        data[(offset + 1):(offset + length(v.data))] .= v.data
    end
    return QuantumObject(data, last(first(components)).type, Dimensions(S, Space(1)))
end

function _check_component(S::SumSpace, k::Int, s::AbstractSpace)
    (S.spaces[k] == s) && return nothing

    # a direct sum of consecutive summands of S
    run = direct_sum(s).spaces
    r = k:(k + length(run) - 1)
    ((last(r) <= length(S.spaces)) && all(i -> S.spaces[r[i]] == run[i], eachindex(run))) ||
        throw(DimensionMismatch("The dims of the component $k do not match the summands of the SumSpace."))
    return nothing
end

@doc raw"""
    direct_sum([A₁, A₂, ...])
    direct_sum((A₁, A₂, ...))

Return the elements stacked into one ket or bra, as in QuTiP. [`Operator`](@ref)s are vectorized with [`mat2vec`](@ref). Numbers take the type of the others (only numbers give a [`Ket`](@ref)).
"""
direct_sum(ele::AbstractVector) = direct_sum(Tuple(ele))
# numbers to ket
direct_sum(ele::Tuple{Vararg{Number}}) = QuantumObject([ele...], Ket(), SumSpace(map(x -> Space(1), ele)...))

# operators become opbras or opkets based on the qobjs in the tuple
function direct_sum(ele::Tuple{Vararg{Union{QuantumObject{<:Union{Bra, Ket, Operator, OperatorBra, OperatorKet}}, Number}}})
    has_opbra = any(isoperbra, ele)
    vectors = map(x -> isoper(x) ? (has_opbra ? mat2vec(x)' : mat2vec(x)) : x, ele)
    return direct_sum(vectors...)
end

direct_sum(::Any...) = throw(ArgumentError("Invalid combination of Qobj types for direct sum."))

@doc raw"""
    direct_sum(blocks::AbstractMatrix)

Return the [`Operator`](@ref) (or [`SuperOperator`](@ref)) made of a matrix of blocks, where `nothing` stands for a zero block, e.g. `direct_sum([A B; nothing D])`.

The blocks in the same row must have the same `to` space, and the blocks in the same column the same `from` space, so each row and each column needs at least one block (otherwise, use `direct_sum(S_to, S_from, (i, j) => A, ...)`).

# Examples

```jldoctest
julia> a = destroy(4);

julia> direct_sum([qeye(2) nothing; nothing a]) == qeye(2) ⊕ a
true

julia> B = direct_sum([sigmax() basis(2, 0) * basis(4, 1)'; nothing a]);

julia> direct_component(B, 1, 2) == basis(2, 0) * basis(4, 1)'
true
```
"""
function direct_sum(blocks::AbstractMatrix)
    any(b -> issuper(b) || isoperket(b) || isoperbra(b), blocks) && any(b -> isoper(b) || isket(b) || isbra(b), blocks) && throw(ArgumentError("Invalid combination of Qobj types for direct sum."))
    to = [_line_space(blocks[i, :], :to, "row $i") for i in axes(blocks, 1)]
    from = [_line_space(blocks[:, j], :from, "column $j") for j in axes(blocks, 2)]
    S_to, S_from = SumSpace(to...), SumSpace(from...)
    return direct_sum(S_to, S_from, (Tuple(idx) => b for (idx, b) in pairs(IndexCartesian(), blocks) if !isnothing(b))...)
end

# the `to` (or `from`) space of the blocks in a row (or column), which must be the same
function _line_space(line, side::Symbol, name::String)
    spaces = [b isa Number ? Space(1) : getfield(b.dimensions, side) for b in line if !isnothing(b)]
    isempty(spaces) && throw(ArgumentError("The $name has only zero blocks, so its dims are unknown."))
    allequal(spaces) || throw(DimensionMismatch("The blocks in the $name have different dims."))
    return first(spaces)
end

@doc raw"""
    direct_sum([[A₁₁, A₁₂], [A₂₁, A₂₂]])

Same as `direct_sum([A₁₁ A₁₂; A₂₁ A₂₂])`, to mimic QuTiP.
"""
direct_sum(rows::AbstractVector{<:AbstractVector}) = direct_sum(stack(rows; dims = 1))

@doc raw"""
    direct_sum(S_to::SumSpace, S_from::SumSpace, (i, j) => A, ...)

Return the [`Operator`](@ref) (or [`SuperOperator`](@ref)) from `S_from` to `S_to` whose block `(i, j)` is `A`, and which is zero in the blocks that are not given. As for the vectors, the dims of `A` can also span several consecutive summands of `S_to` and `S_from`, starting from the `i`-th and the `j`-th.
"""
# (at least one block, otherwise `direct_sum(S_to, S_from)` would be the direct sum of two spaces)
function direct_sum(S_to::SumSpace, S_from::SumSpace, b1::Pair{<:NTuple{2, Int}, <:Union{QuantumObject, Number}}, bs::Pair{<:NTuple{2, Int}, <:Union{QuantumObject, Number}}...)
    blocks = (b1, bs...)
    type = any(b -> issuper(b.second) || isoperket(b.second) || isoperbra(b.second), blocks) ? SuperOperator() : Operator()
    type isa SuperOperator && any(b -> isoper(b.second) || isket(b.second) || isbra(b.second), blocks) && throw(ArgumentError("Invalid combination of Qobj types for direct sum."))

    I, J, V = Int[], Int[], promote_type(map(b -> eltype(b.second), blocks)...)[]
    for ((i, j), A) in blocks
        A = A isa Number ? QuantumObject([A;;]) : A
        _check_component(S_to, i, A.dimensions.to)
        _check_component(S_from, j, A.dimensions.from)
        Ai, Aj, Av = findnz(sparse(A.data[:, :]))
        append!(I, Ai .+ (first(_summand_range(S_to, i)) - 1))
        append!(J, Aj .+ (first(_summand_range(S_from, j)) - 1))
        append!(V, Av)
    end
    return QuantumObject(sparse(I, J, V, get_size(S_to), get_size(S_from)), type, Dimensions(S_to, S_from))
end

@doc raw"""
    direct_component(v::QuantumObject, k)
    direct_component(A::QuantumObject, i, j)
    direct_component(A::QuantumObjectEvolution, i, j)

Return the `k`-th component of a [`Ket`](@ref), [`Bra`](@ref), [`OperatorKet`](@ref) or [`OperatorBra`](@ref) `v` of a [`SumSpace`](@ref), or the block `(i, j)` of an [`Operator`](@ref) (or [`SuperOperator`](@ref)) `A` between two [`SumSpace`](@ref)s. Works for both [`QuantumObject`](@ref) and [`QuantumObjectEvolution`](@ref), returning the same type.

The indices can also be ranges of consecutive summands, e.g. `direct_component(A, 1:2, 1:2)`, in which case the result acts on the direct sum of these summands.

See also [`direct_sum`](@ref) and [`set_direct_component`](@ref).
"""
function direct_component(
        v::QuantumObject{VType, <:Dimensions{<:SumSpace}},
        k::Union{Int, UnitRange{Int}},
    ) where {VType <: Union{Ket, OperatorKet}}
    S = v.dimensions.to
    return QuantumObject(v.data[_summand_range(S, k)], v.type, Dimensions(_summand_space(S, k), Space(1)))
end

# separated for type stability
direct_component(v::QuantumObject{Bra, <:Dimensions{Space, <:SumSpace}}, k::Union{Int, UnitRange{Int}}) = direct_component(v', k)'
direct_component(v::QuantumObject{OperatorBra, <:Dimensions{Space, <:SumSpace}}, k::Union{Int, UnitRange{Int}}) = direct_component(v', k)'

function direct_component(
        A::QuantumObject{OpType, <:Dimensions{<:SumSpace, <:SumSpace}},
        i::Union{Int, UnitRange{Int}},
        j::Union{Int, UnitRange{Int}},
    ) where {OpType <: Union{Operator, SuperOperator}}
    to, from = A.dimensions.to, A.dimensions.from
    data = A.data[_summand_range(to, i), _summand_range(from, j)]
    return QuantumObject(data, A.type, Dimensions(_summand_space(to, i), _summand_space(from, j)))
end

function direct_component(
        A::QuantumObjectEvolution{OpType, <:Dimensions{<:SumSpace, <:SumSpace}},
        i::Union{Int, UnitRange{Int}},
        j::Union{Int, UnitRange{Int}},
    ) where {OpType <: Union{Operator, SuperOperator}}
    to, from = A.dimensions.to, A.dimensions.from
    r1, r2 = _summand_range(to, i), _summand_range(from, j)
    data = _multiplier_linear_map(M -> M[r1, r2], A.data)
    return QuantumObjectEvolution(data, A.type, Dimensions(_summand_space(to, i), _summand_space(from, j)))
end

# the space of the k-th summand, or the direct sum of the summands in the range k
_summand_space(S::SumSpace, k::Int) = S.spaces[k]
_summand_space(S::SumSpace, k::UnitRange{Int}) = SumSpace(S.spaces[k])

@doc raw"""
    set_direct_component(v::QuantumObject, c, k)
    set_direct_component(A::QuantumObject, c, i, j)

Return the direct sum `v` with its `k`-th component replaced by `c`, or `A` with its block `(i, j)` replaced by `c`. The result is built again with [`direct_sum`](@ref), so `c` can have other dims than what it replaces (e.g. a ket where there was a number). For an operator, `c` can be `nothing`, which is a zero block. The indices can also be ranges of consecutive summands, which `c` replaces together.

See also [`direct_component`](@ref).

# Examples

```jldoctest
julia> set_direct_component(basis(2, 0) ⊕ basis(3, 1), 2 * basis(3, 1), 2) == basis(2, 0) ⊕ (2 * basis(3, 1))
true

julia> set_direct_component(direct_sum(1, basis(2, 0)), basis(3, 1), 1) == basis(3, 1) ⊕ basis(2, 0)
true

julia> set_direct_component(sigmax() ⊕ num(3), nothing, 1, 1) == (0 * sigmax()) ⊕ num(3)
true
```
"""
function set_direct_component(v::QuantumObject{<:Union{Ket, OperatorKet}, <:Dimensions{<:SumSpace}}, c::Union{QuantumObject, Number}, k::Union{Int, UnitRange{Int}})
    components = [direct_component(v, i) for i in eachindex(v.dimensions.to.spaces)]
    direct_component(v, k) # check if k is within bounds
    return direct_sum(components[1:(first(k) - 1)]..., c, components[(last(k) + 1):end]...)
end
# two separate methods for type inference of the adjoint.
set_direct_component(v::QuantumObject{Bra, <:Dimensions{Space, <:SumSpace}}, c::Union{QuantumObject, Number}, k::Union{Int, UnitRange{Int}}) = set_direct_component(v', c', k)'
set_direct_component(v::QuantumObject{OperatorBra, <:Dimensions{Space, <:SumSpace}}, c::Union{QuantumObject, Number}, k::Union{Int, UnitRange{Int}}) = set_direct_component(v', c', k)'

function set_direct_component(A::QuantumObject{<:Union{Operator, SuperOperator}, <:Dimensions{<:SumSpace, <:SumSpace}}, c::Union{QuantumObject, Number, Nothing}, i::Union{Int, UnitRange{Int}}, j::Union{Int, UnitRange{Int}})
    rows = [1:(first(i) - 1); [i]; (last(i) + 1):length(A.dimensions.to.spaces)]
    columns = [1:(first(j) - 1); [j]; (last(j) + 1):length(A.dimensions.from.spaces)]
    blocks = Any[direct_component(A, r, s) for r in rows, s in columns]
    blocks[first(i), first(j)] = c
    return direct_sum(blocks)
end

# typed methods
Base.vcat(A::QuantumObject{<:Union{Ket, OperatorKet, Operator}}, Bs::QuantumObject{<:Union{Ket, OperatorKet, Operator}}...) = direct_sum((A, Bs...))
Base.vcat(::QuantumObject, ::QuantumObject...) = throw(ArgumentError("Invalid combination of Qobj types for direct sum."))
Base.hcat(A::QuantumObject, Bs::QuantumObject...) = vcat(map(x -> isoper(x) ? x : x', (A, Bs...))...)'
function Base.hvcat(rows::Tuple{Vararg{Int}}, blocks::QuantumObject...)
    allequal(rows) || throw(ArgumentError("Each row must have the same number of blocks."))
    return direct_sum(permutedims(reshape(collect(blocks), first(rows), :)))
end
