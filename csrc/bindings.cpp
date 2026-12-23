#include "blockwise.h"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.doc() = "Tiled attention as host C++ over ATen operations. No CUDA device code.";
  // Release the GIL: no Python objects are touched while the tiles are processed.
  using release_gil = py::call_guard<py::gil_scoped_release>;
  m.def("forward", &blockwise_forward, release_gil());
  m.def("backward", &blockwise_backward, release_gil());
}
