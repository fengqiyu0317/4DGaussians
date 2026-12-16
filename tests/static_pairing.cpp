// Exercise the exact header used by both CUDA schedulers using a host compiler.
#include "static_pairing.cuh"

#include <algorithm>
#include <cassert>
#include <vector>

struct Raster {
    int tile_width, tile_height, intersections;
    const int* offsets;
};

void check(int width, int height, int deform_tiles, bool ties = false) {
    const int tiles = width * height;
    std::vector<int> weights(tiles), offsets(tiles);
    int total = 0;
    for (int i = 0; i < tiles; ++i) {
        offsets[i] = total;
        weights[i] = ties ? 0 : (i * 13 + 5) % 17;
        total += weights[i];
    }
    const Raster raster{width, height, total, offsets.data()};
    std::vector<int> owner(deform_tiles, -1);
    for (int b = 0; b < tiles; ++b) {
        const auto tasks = gsplat_v8::static_deform_tasks(raster, deform_tiles, b);
        for (int t = tasks.first; t < deform_tiles; t = tasks.next(t, tiles)) {
            assert(t >= 0 && owner[t] == -1);
            owner[t] = b;
        }
    }

    // Independent oracle: enumerate groups, select the earliest maximum.
    const int base = deform_tiles < tiles ? 0 : tiles;
    const int extra = deform_tiles - base;
    for (int t = 0; t < deform_tiles; ++t) {
        int expected = t % tiles;
        if (t >= base && extra < tiles) {
            const auto begin = weights.begin() + (t-base) * tiles / extra;
            const auto end = weights.begin() + (t-base+1) * tiles / extra;
            expected = static_cast<int>(std::max_element(begin, end) - weights.begin());
        }
        assert(owner[t] == expected);
    }
}

int main() {
    for (int r = 1; r <= 64; ++r) {
        for (int d = 0; d <= 3*r+1; ++d) {
            check(r, 1, d);
            check(r, 1, d, true);
        }
    }
    check(85, 64, 2476);
    check(50, 50, 149);
}
