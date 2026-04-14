#include "gradient_optimizer/traj_generator.h"

using namespace std;
using namespace Eigen;

void TrajGenerator::QPGeneration(float traj_time)
{
    const static auto Factorial = [](int x)
    {
        int fac = 1;
        for (int i = x; i > 0; i--)
            fac = fac * i;
        return fac;
    };

    /*  Produce Mapping Matrix A to the entire trajectory.  */
    _A = MatrixXd::Zero(6, 6);
    for (int i = 0; i < 3; i++)
    {
        _A(2 * i, i) = Factorial(i);
        for (int j = i; j < 6; j++)
            _A(2 * i + 1, j) = Factorial(j) / Factorial(j - i) * pow(traj_time, j - i);
    }

    /*  Produce the Minimum Jerk cost function, the Hessian Matrix  */
    MatrixXd H = MatrixXd::Zero(6, 6);
    for (int i = 3; i < 6; i++)
    {
        for (int j = 3; j < 6; j++)
        {
            H(i, j) = i * (i - 1) * (i - 2) * j * (j - 1) * (j - 2) / (i + j - 5) * pow(traj_time, (i + j - 5));
        }
    }
    _Q = H; // Only minimum Jerk term is considered here inf the Hessian matrix
    // std::cout << "A: " << _A << std::endl;
    // std::cout << "Q: " << _Q << std::endl;
    StackOptiDep();
}

void TrajGenerator::StackOptiDep()
{
    double num_f = 3;  // initial positions, velocities, and accelerations
    double num_p = 3;
    double num_d = 6;

    MatrixXd Ct = MatrixXd::Zero(num_d, num_f + num_p);
    Ct(0, 0) = 1;
    Ct(2, 1) = 1;
    Ct(4, 2) = 1; // Stack the start point

    Ct(1, 3) = 1; // Stack the end point
    Ct(3, 4) = 1;
    Ct(5, 5) = 1;


    _C = Ct.transpose(); // one row only have single one, so c * ct = E
    _L = _A.inverse() * Ct; // _L * [dF, dp].T is coefficient of traj

    MatrixXd B_ = _A.inverse();
    _R = _C * B_.transpose() * _Q * (_A.inverse()) * Ct; // minimum jerk

    _Rff.resize(3, 3);
    _Rfp.resize(3, 3);
    _Rpf.resize(3, 3);
    _Rpp.resize(3, 3);

    _Rff = _R.block(0, 0, 3, 3);
    _Rfp = _R.block(0, 3, 3, 3);
    _Rpf = _R.block(3, 0, 3, 3);
    _Rpp = _R.block(3, 3, 3, 3);
}

Eigen::MatrixXd TrajGenerator::getA() { return _A; }
Eigen::MatrixXd TrajGenerator::getQ() { return _Q; }
Eigen::MatrixXd TrajGenerator::getC() { return _C; }
Eigen::MatrixXd TrajGenerator::getL() { return _L; }
Eigen::MatrixXd TrajGenerator::getR() { return _R; }

Eigen::MatrixXd TrajGenerator::getRff() { return _Rff; }
Eigen::MatrixXd TrajGenerator::getRpp() { return _Rpp; }
Eigen::MatrixXd TrajGenerator::getRpf() { return _Rpf; }
Eigen::MatrixXd TrajGenerator::getRfp() { return _Rfp; }
