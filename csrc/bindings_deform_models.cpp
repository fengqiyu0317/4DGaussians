// PyBind11 bindings for multi-model Deform evaluation kernels (E-D3DGS & Deformable-3D-Gaussians).
//
// Structure:
// - Exposes uniform forward(inputs) and resources() entry points across all compiled variants.

#include <torch/extension.h>
#include <vector>

std::vector<torch::Tensor> deform_model_forward(const std::vector<torch::Tensor>& inputs);
std::vector<int64_t> deform_model_resources();

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("forward", &deform_model_forward, pybind11::arg("inputs"));
    m.def("resources", &deform_model_resources);
}
