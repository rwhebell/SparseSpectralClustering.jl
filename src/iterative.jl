@xport function iterativeBipartition(features::AbstractVector{FEATURE_TYPE},
    similarityFunc::SF,
    badnessFunc::BF,
    neighbourLists;
    plotFunc = (idxs,iter)->nothing,
    maxClusters = length(features),
    maxSubClusters = 2,
    params = nothing
) where {FEATURE_TYPE, SF, BF}

    # similarityFunc : (FEATURE_TYPE, FEATURE_TYPE) -> Real
    # badnessFunc : (Vec{FEATURE_TYPE}, params::Any) -> Real (high badness clusters are split first. A badness of 0 indicates we should stop splitting)

    ## Setup
    N = length(features)
    idxs = ones(Int, N)
    mask = BitVector(undef, N)

    QueueEltype = @NamedTuple{badness::Float64, len::Int}
    queue = PriorityQueue{Int, QueueEltype}(Base.Order.Reverse)
    push!(queue,
        1 => (
            badness = badnessFunc(features, params),
            len = N
        )
    )

    ## Make similarity (affinity) matrix, S
    S = makeSimilarityMatrix(features, similarityFunc, neighbourLists, params)
    @debug "Similarity matrix density = $(nnz(S)/length(S))"

    iter = 0
    plotFunc(idxs, iter)

    while !isempty(queue) && maximum(idxs) < maxClusters
        # implicit assumption that numClusters == lastClusterIdx (i.e., there are no empty clusters)

        i, (badness, len) = popfirst!(queue)
        mask .= idxs .== i
        @debug "Cluster $i: length=$len."

        if len == 1 || badness == 0
            @debug "\tCluster $i is final."
            continue
        end

        if len == 2
            split = [1, 2]
            t = 0
        else
            split, t, _ = @timed clusterDisconnected(S[mask, mask]; minClusters=2, maxClusters=maxSubClusters)
        end

        if length(unique(split)) == 1
            # could not split the cluster based on the Fiedler vector
            # push nothing to the queue
            @warn "\tSplit failed on cluster $i in $(t)s."
            continue
        else
            subClusterLengths = [count(==(j), split) for j in unique(split)]
            @debug "\tSplit successful in $(t)s. \n\t\tlengths = $subClusterLengths"
        end

        inClusterIdxsView = view(idxs, mask)
        for s in unique(split)

            if s == 1
                thisClusterIdx = i
            else
                thisClusterIdx = maximum(idxs) + 1
            end

            inSplit = split .== s

            inClusterIdxsView[inSplit] .= thisClusterIdx

            @debug "\tNew cluster #$thisClusterIdx: length $(count(inSplit))"

            badness = badnessFunc(features[mask][inSplit], params)
            len = count(inSplit)
            push!(queue,
                thisClusterIdx => (; badness, len)
            )

        end

        iter += 1
        plotFunc(idxs, iter)

    end

    return idxs

end
