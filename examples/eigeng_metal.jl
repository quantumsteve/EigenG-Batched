# Calling the EigenG-Batched Metal backend from Julia.
#
# Build the shared library and the kernel library first:
#
#   make -f Makefile_metal dylib
#
# then run this file to check it against LinearAlgebra:
#
#   julia examples/eigeng_metal.jl
#
# EIGENG_METAL_DYLIB and EIGENG_METAL_LIB name the .dylib and .metallib;
# both default to the repository root.

module EigenGMetal

const root = normpath(joinpath(@__DIR__, ".."))
const libeigeng = get(ENV, "EIGENG_METAL_DYLIB",
                      joinpath(root, "libeigenGbatch-metal.dylib"))

const SUCCESS = 0
const ERROR_CONVERGENCE = 5

function __init__()
    # The library looks for the metallib beside the executable (Julia's bin/)
    # and then in the current directory, so name it before the first call.
    get!(ENV, "EIGENG_METAL_LIB",
         joinpath(root, "eigen_GPU_batch_metal.metallib"))
end

# Status of the most recent call on this thread, and for a convergence
# failure the batch index of the first matrix that failed (else -1).
function last_status()
    index = Ref{Cint}(-1)
    status = ccall((:eigen_GPU_batch_last_status, libeigeng), Cint,
                   (Ref{Cint},), index)
    return Int(status), Int(index[])
end

for (T, f) in ((Float32, :eigen_GPU_batch_FP),
               (ComplexF32, :eigen_GPU_batch_CP))
    @eval function _solve(L, nm, n, m, a::Array{$T}, w, wk)
        ccall(($(QuoteNode(f)), libeigeng), Cvoid,
              (Cint, Cint, Cint, Cint, Ptr{$T}, Ptr{Cvoid}, Ptr{Cvoid},
               Ptr{Cvoid}),
              L, nm, n, m, a, w, wk, C_NULL)
    end
end

"""
    batched_eigen!(A; m = size(A, 2)) -> w

Eigen-decompose the `L` real symmetric (`Float32`) or complex Hermitian
(`ComplexF32`) matrices stored in `A`, an `nm × n × L` array (`nm ≥ n`).
Only the upper triangle of each matrix is read. The first `m` columns of
each matrix are overwritten with its eigenvectors; the `m × L` eigenvalues
are returned in ascending order. Requires `n ≤ 512`.
"""
function batched_eigen!(A::Array{T,3};
                        m::Integer = size(A, 2)) where {T<:Union{Float32,ComplexF32}}
    nm, n, L = size(A)
    # Workspace query: with wk == NULL the byte count is written into w.
    lwork = Ref{Csize_t}(0)
    _solve(L, nm, n, m, A, lwork, C_NULL)
    workspace = Vector{T}(undef, max(1, cld(lwork[], sizeof(T))))
    w = Matrix{Float32}(undef, m, L)
    _solve(L, nm, n, m, A, w, workspace)
    status, index = last_status()
    if status == ERROR_CONVERGENCE
        error("EigenG Metal: matrix $index did not converge")
    elseif status != SUCCESS
        error("EigenG Metal error $status")
    end
    return w
end

end # module

if abspath(PROGRAM_FILE) == @__FILE__
    using .EigenGMetal, LinearAlgebra, Random
    Random.seed!(1)
    failed = false
    for T in (Float32, ComplexF32), (n, L) in ((6, 600), (32, 64), (128, 16))
        A = randn(T, n, n, L)
        for k in 1:L
            A[:, :, k] = Hermitian(A[:, :, k])
        end
        A0 = copy(A)
        w = EigenGMetal.batched_eigen!(A)
        residual = maximum(1:L) do k
            V = A[:, :, k]
            opnorm(A0[:, :, k] * V - V * Diagonal(w[:, k]), 1) /
                opnorm(A0[:, :, k], 1)
        end
        value_error = maximum(1:L) do k
            exact = eigvals(Hermitian(Matrix{widen(T)}(A0[:, :, k])))
            maximum(abs.(w[:, k] .- exact)) / maximum(abs.(exact))
        end
        ok = residual < 1e-4 && value_error < 1e-5
        global failed |= !ok
        println(rpad(T, 11), " n=", rpad(n, 4), "L=", rpad(L, 4),
                "residual ", round(residual; sigdigits = 2),
                "  eigenvalue error ", round(value_error; sigdigits = 2),
                ok ? "" : "  FAILED")
    end
    exit(failed ? 1 : 0)
end
