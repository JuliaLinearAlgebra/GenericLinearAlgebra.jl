using Test

# @testset "The LinearAlgebra Test Suite" begin
include("juliaBLAS.jl")
include("cholesky.jl")
include("ldlt.jl")
include("qr.jl")
include("eigenselfadjoint.jl")
include("eigengeneral.jl")
include("eigengeneralized.jl")
include("tridiag.jl")
include("svd.jl")
include("lapack.jl")
# end
