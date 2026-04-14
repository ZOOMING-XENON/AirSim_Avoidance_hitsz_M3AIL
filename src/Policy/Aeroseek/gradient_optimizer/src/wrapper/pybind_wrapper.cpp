#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/eigen.h>

#include "gradient_optimizer/traj_optimization_bridge.h"

namespace py = pybind11;

PYBIND11_MODULE(traj_opt_bridge, m) {
    py::class_<TrajOptimizationBridge>(m, "TrajOptimizationBridge")
        .def(py::init<>())
        .def("getCostAndGradientBatch_v1", &TrajOptimizationBridge::getCostAndGradientBatch_v1)
        .def("getCostAndGradientBatch_v2", &TrajOptimizationBridge::getCostAndGradientBatch_v2);
}
