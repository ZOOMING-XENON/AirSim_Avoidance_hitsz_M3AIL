#ifndef __TRAJ_GENERATOR_H__
#define __TRAJ_GENERATOR_H__

#include <Eigen/Eigen>
#include <yaml-cpp/yaml.h>

#include <stdio.h>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

class TrajGenerator
{

public:
    Eigen::MatrixXd _Path;
    Eigen::VectorXd _Time;

    TrajGenerator() = default;
    ~TrajGenerator() = default;

    void QPGeneration(float Time);
    void StackOptiDep(); // Stack the optimization's dependency, the intermediate matrix and initial derivatives

    Eigen::MatrixXd getA();
    Eigen::MatrixXd getQ();
    Eigen::MatrixXd getC();
    Eigen::MatrixXd getL();
    Eigen::MatrixXd getR();

    Eigen::MatrixXd getRpp();
    Eigen::MatrixXd getRff();
    Eigen::MatrixXd getRfp();
    Eigen::MatrixXd getRpf();

private:
    Eigen::MatrixXd _A; // Mapping matrix
    Eigen::MatrixXd _Q; // Hessian matrix
    Eigen::MatrixXd _C; // Selection matrix
    Eigen::MatrixXd _L; // A.inv() * C.transpose()

    Eigen::MatrixXd _R;
    Eigen::MatrixXd _Rff;
    Eigen::MatrixXd _Rpp;
    Eigen::MatrixXd _Rpf;
    Eigen::MatrixXd _Rfp;
};

#endif // __TRAJ_GENERATOR_H__