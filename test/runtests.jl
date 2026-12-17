using BenchmarkTools
using Distances
using LinearAlgebra
using NearestNeighbors
using Random
using SparseSpectralClustering
using StaticArrays
using Statistics
using Test

using Logging
Logging.disable_logging(Logging.Warn)

@test begin

    d = 2
    n = 50
    θ = range(0, 360, length=n+1)[1:end-1]
    X = [
        0.5cosd.(θ)'  cosd.(θ)'
        0.5sind.(θ)'  sind.(θ)'
    ]
    groups = [1:n, n+1:2n]

    m = 10
    σ = 0.2
    S = SparseSpectralClustering.knnSimilarity(X, m, σ)

    @assert S == transpose(S)

    ids = spectralcluster(S, 2)

    return allequal(ids[groups[1]]) &&
        allequal(ids[groups[2]]) &&
        ids[groups[1][1]] != ids[groups[2][1]]

end


@test begin

    d = 2
    n = 1_000
    θ = range(0, 360, length=n+1)[1:end-1]
    X = [
        0.5cosd.(θ)'  cosd.(θ)'  2cosd.(θ)'
        0.5sind.(θ)'  sind.(θ)'  2sind.(θ)'
    ]
    groups = [1:n, n+1:2n, 2n+1:3n]

    # make neighbour lists and splitting settings
    m = 10
    tree = KDTree(X)
    neighbours = [
        knn(tree, X[:,i], m)[1] for i in 1:length(groups)*n
    ]
    σ = 0.2
    similarityFunc = (x,y,σ) -> exp(-norm(x-y)^2 / σ^2)
    badnessFunc = (_,_) -> Inf

    ids = SparseSpectralClustering.iterativeBipartition(
        SVector{d}.(eachcol(X)),
        similarityFunc,
        badnessFunc,
        neighbours;
        maxClusters = 3,
        maxSubClusters = 2,
        params = σ
    )

    return allequal(ids[groups[1]]) &&
        allequal(ids[groups[2]]) &&
        allequal(ids[groups[3]]) &&
        ids[groups[1][1]] != ids[groups[2][1]] &&
        ids[groups[1][1]] != ids[groups[3][1]] &&
        ids[groups[2][1]] != ids[groups[3][1]]

end

function profileManySmallClusters(n)

    d = 2 # dimension
    m = 10 # num neighbours (controls similarity matrix density)
    σ = 0.5

    xs = randn(SVector{d,Float64}, n)

    tree = KDTree(xs)
    neighbours = [
        knn(tree, xs[i], m)[1] for i in 1:n
    ]

    similarityFunc = (x,y,σ) -> exp(-norm(x-y)^2 / σ^2)

    badnessFunc = (ys,_) -> begin
        ȳ = mean(ys)
        maximum(ys) do y
            SqEuclidean()(y, ȳ)
        end
    end

    @profview begin
        SparseSpectralClustering.iterativeBipartition(
            xs,
            similarityFunc,
            badnessFunc,
            neighbours;
            maxClusters = n,
            maxSubClusters = 2,
            params = σ
        )
    end

    # return true

    #TODO: implement performance regression testing

end