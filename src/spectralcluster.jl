@xport function spectralcluster(S::AbstractMatrix{T}, k) where {T}

    return clusterDisconnected(S, minClusters=k, maxClusters=k)

end

@xport function spectralcluster(features::AbstractVector{FEATURE_TYPE},
    similarityFunc::SF,
    neighbourLists,
    k::Int;
    params = nothing
) where {FEATURE_TYPE, SF}

    S = makeSimilarityMatrix(features, similarityFunc, neighbourLists, params)
    return spectralcluster(S, k)

end