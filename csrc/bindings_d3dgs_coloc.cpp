// PyBind11 bindings for Deformable-3D-Gaussians (D8/W256) v8 + Raster v8 Colocation kernels.
//
// Structure:
// - Exposes forward(...), resources(), and standalone_resources() matching the
//   multi-model Colocation Python contract.

#include <torch/extension.h>
#include <vector>

std::vector<torch::Tensor> d3dgs_coloc_v8_forward(
    const std::vector<torch::Tensor>& raster,
    const std::vector<torch::Tensor>& deform,
    int64_t width,
    int64_t height,
    int64_t blocks,
    int64_t mode,
    int64_t early_stop_mode,
    int64_t min_stop_tiles,
    bool profile,
    bool verify_counts);

std::vector<int64_t> d3dgs_coloc_v8_resources();
std::vector<std::vector<int64_t>> d3dgs_coloc_v8_standalone_resources();

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("forward", &d3dgs_coloc_v8_forward,
          pybind11::arg("raster"),
          pybind11::arg("deform"),
          pybind11::arg("width"),
          pybind11::arg("height"),
          pybind11::arg("blocks") = 0,
          pybind11::arg("mode") = 2,
          pybind11::arg("early_stop_mode") = 0,
          pybind11::arg("min_stop_tiles") = 0,
          pybind11::arg("profile") = false,
          pybind11::arg("verify_counts") = false);
    m.def("resources", &d3dgs_coloc_v8_resources);
    m.def("standalone_resources", &d3dgs_coloc_v8_standalone_resources);
}
