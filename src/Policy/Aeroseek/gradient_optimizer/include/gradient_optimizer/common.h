#ifndef __COMMON_H__
#define __COMMON_H__

#include <Eigen/Eigen>

using Scalar = float;
// Define `Dynamic` matrix size.
static constexpr int Dynamic = Eigen::Dynamic;
// Using shorthand for `Matrix<rows, cols>` with scalar type.
template <int rows = Dynamic, int cols = Dynamic>
using Matrix = Eigen::Matrix<Scalar, rows, cols>;
template <int rows = Dynamic, int cols = Dynamic>
using MatrixRowMajor = Eigen::Matrix<Scalar, rows, cols, Eigen::RowMajor>;
// Using shorthand for `Vector<rows>` with scalar type.
template <int rows = Dynamic>
using Vector = Matrix<rows, 1>;
// Vector int
template <int rows = Dynamic>
using IntVector = Eigen::Matrix<int, rows, 1>;
// Vector float
template <int rows = Dynamic>
using FloatVector = Eigen::Matrix<float, rows, 1>;
// Using `Ref` for modifier references.
template <class Derived>
using Ref = Eigen::Ref<Derived>;
// Using `ConstRef` for constant references.
template <class Derived>
using ConstRef = const Eigen::Ref<const Derived>;
// Using `Quaternion` with type.
using Quaternion = Eigen::Quaternion<Scalar>;
#endif // __COMMON_H__