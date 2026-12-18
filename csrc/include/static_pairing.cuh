// Static, candidate-aware CTA pairing. Keep the index arithmetic usable by
// host-only unit tests without CUDA or PyTorch headers.
#pragma once

#ifdef __CUDACC__
#define GSPLAT_PAIR_INLINE __device__ __forceinline__
#else
#define GSPLAT_PAIR_INLINE inline
#endif

namespace gsplat_v8 {

template <typename Raster>
GSPLAT_PAIR_INLINE int tile_candidates_v8(
    const Raster& p, int tile) {
    const int tiles = p.tile_width * p.tile_height;
    return (tile == tiles - 1 ? p.intersections : p.offsets[tile + 1]) - p.offsets[tile];
}

// Partition [0, tiles) into `groups` disjoint contiguous intervals (0 < groups < tiles)
// and return the interval index in [0, groups) if `block` has the highest Gaussian
// candidate count in its interval (strict-greater tie-break), else -1.
template <typename Raster>
GSPLAT_PAIR_INLINE int candidate_group_rank_v8(
    const Raster& p, int groups, int block) {
    const int tiles = p.tile_width * p.tile_height;
    if (groups <= 0 || groups >= tiles || block < 0 || block >= tiles) {
        return -1;
    }
    const long long group =
        ((static_cast<long long>(block) + 1) * groups - 1) / tiles;
    const int begin = static_cast<int>((group * tiles) / groups);
    const int end = static_cast<int>(((group + 1) * tiles) / groups);
    int best = begin;
    int best_count = tile_candidates_v8(p, begin);
    for (int t = begin + 1; t < end; ++t) {
        const int count = tile_candidates_v8(p, t);
        if (count > best_count) {
            best = t;
            best_count = count;
        }
    }
    return best == block ? static_cast<int>(group) : -1;
}

// One raster tile per CTA. A task >= deform_tiles is the end sentinel.
// Only the first two assignments can be irregular. Further tiles use grid stride.
struct StaticDeformTasks {
    int first;
    int second;

    GSPLAT_PAIR_INLINE int next(int tile, int raster_tiles) const {
        return tile == first ? second : tile + raster_tiles;
    }
};

template <typename Raster>
GSPLAT_PAIR_INLINE StaticDeformTasks static_deform_tasks(
    const Raster& raster, int deform_tiles, int block) {
    const int tiles = raster.tile_width * raster.tile_height;
    if (deform_tiles < tiles) {
        const int rank = candidate_group_rank_v8(raster, deform_tiles, block);
        return {rank < 0 ? deform_tiles : rank, deform_tiles};
    }
    const int extras = deform_tiles - tiles;
    if (extras > 0 && extras < tiles) {
        const int rank = candidate_group_rank_v8(raster, extras, block);
        return {block, rank < 0 ? deform_tiles : tiles + rank};
    }
    return {block, block + tiles};
}

}  // namespace gsplat_v8

#undef GSPLAT_PAIR_INLINE
