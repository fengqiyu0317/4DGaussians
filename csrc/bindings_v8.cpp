// PyBind11 bindings for gsplat_v8 standalone and fused kernel variants.
//
// Structure:
// - Exposes the same module interface as bindings_tensor_v7_ca.cpp so bench.py
//   can load and evaluate v7 and v8 variants interchangeably.

#include <torch/extension.h>

std::vector<torch::Tensor> gsplat_v8_mixed_forward(
    const std::vector<torch::Tensor>& raster,
    const std::vector<torch::Tensor>& mlp,
    int64_t width, int64_t height, int64_t blocks, int64_t mode,
    bool profile, bool candidate_aware);
std::vector<torch::Tensor> gsplat_v8_raster_forward(
    const std::vector<torch::Tensor>& raster, int64_t width, int64_t height);
std::vector<torch::Tensor> gsplat_v8_mlp_forward(
    const std::vector<torch::Tensor>& mlp, int64_t blocks);
std::vector<int64_t> gsplat_v8_resources();
std::vector<std::vector<int64_t>> gsplat_v8_standalone_resources();

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("forward", &gsplat_v8_mixed_forward,
          pybind11::arg("raster"), pybind11::arg("mlp"),
          pybind11::arg("width"), pybind11::arg("height"),
          pybind11::arg("blocks") = 0, pybind11::arg("mode") = 2,
          pybind11::arg("profile") = false, pybind11::arg("candidate_aware") = true);
    m.def("mlp_forward", &gsplat_v8_mlp_forward,
          pybind11::arg("mlp"), pybind11::arg("blocks") = 0);
    m.def("raster_forward", &gsplat_v8_raster_forward);
    m.def("resources", &gsplat_v8_resources);
    m.def("standalone_resources", &gsplat_v8_standalone_resources);
}
