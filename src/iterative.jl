@xport function iterativeBipartition(features::AbstractVector{FEATURE_TYPE}, similarityFunc::SF, badnessFunc::BF, neighbourLists;
    plotFunc = (idxs,iter)->nothing,
    maxClusters = length(features),
    params = ()
) where {FEATURE_TYPE, SF, BF}

    # similarityFunc : (FEATURE_TYPE, FEATURE_TYPE) -> Real
    # badnessFunc : (Vec{FEATURE_TYPE}, params::Any) -> Real (high badness clusters are split first. A badness of 0 indicates we should stop splitting)

    maxSubClusters = 5 # make this an optional input?

    ## Setup
    N = length(features)
    idxs = ones(Int, N)
    mask = BitVector(undef, N)

    queue = @NamedTuple{badness::Float64, len::Int, idx::Int}[]
    push!(queue,
        (
            badness = badnessFunc(features, params),
            len = N,
            idx = 1
        )
    )

    ## Make similarity (affinity) matrix, S
    S = makeSimilarityMatrix(features, similarityFunc, neighbourLists, params)
    @info "Similarity matrix density = $(nnz(S)/length(S))"

    iter = 0
    plotFunc(idxs, iter)

    while !isempty(queue) && maximum(idxs) < maxClusters
        # implicit assumption that numClusters == lastClusterIdx (i.e., there are no empty clusters)

        badness, len, i = pop!(queue)
        mask .= idxs .== i
        @info "Cluster $i: length=$len."

        if len == 1 || badness == 0
            @info "\tCluster $i is final."
            continue
        end

        if len == 2
            split = [1, 2]
            t = 0
        else
            # split = splitCluster(S, mask, maxFiedlerIters)
            split, t, _ = @timed clusterDisconnected(S[mask, mask]; minClusters=2, maxClusters=maxSubClusters)
        end

        if length(unique(split)) == 1
            # could not split the cluster based on the Fiedler vector
            # push nothing to the queue
            @warn "\tSplit failed on cluster $i in $(t)s."
            continue
        else
            subClusterLengths = [count(==(j), split) for j in unique(split)]
            @info "\tSplit successful in $(t)s. \n\t\tlengths = $subClusterLengths"
        end

        # lastClusterIdx += 1
        # in_cluster = findall(mask)
        # idxs[in_cluster[split]] .= lastClusterIdx
        # @info "\tSplit complete: lengths $(count(split)), $(count(.!split))."

        inClusterIdxsView = view(idxs, mask)
        for s in unique(split)

            if s == 1
                thisClusterIdx = i
            else
                thisClusterIdx = maximum(idxs) + 1
            end

            inSplit = split .== s

            inClusterIdxsView[inSplit] .= thisClusterIdx

            @info "\tNew cluster #$thisClusterIdx: length $(count(inSplit))"

            badness = badnessFunc(features[mask][inSplit], params)
            len = count(inSplit)
            newQueueItem = (; badness, len, idx=thisClusterIdx)
            splice!(queue, searchsorted(queue, newQueueItem), [newQueueItem])

        end

        iter += 1
        plotFunc(idxs, iter)

    end

    return idxs

end
