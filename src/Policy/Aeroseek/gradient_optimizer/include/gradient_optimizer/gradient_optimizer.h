#ifndef __GRADIENT_OPTIMIZER_H__
#define __GRADIENT_OPTIMIZER_H__

#include <Eigen/Eigen>
#include <yaml-cpp/yaml.h>

#include "gradient_optimizer/common.h"
#include "gradient_optimizer/traj_generator.h"
#include "sdf_tools/collision_map.hpp"
#include "sdf_tools/sdf.hpp"

class GradientOptimizer
{
public:
	GradientOptimizer(const YAML::Node &config);
	~GradientOptimizer() = default;
	void constrains(double &n, double min, double max) const;
	void setBoundary(Eigen::Vector3d min, Eigen::Vector3d max);
	void setSignedDistanceField(std::shared_ptr<sdf_tools::SignedDistanceField> sdf, double resolution);
	void getTimeMatrix(const double &t, Eigen::MatrixXd &T, int order) const;

	void getCostAndGradient_v1(ConstRef<Vector<>> traj_coeff, float traj_time, double &cost, std::vector<double> &grad);
	void getCostAndGradient_v2(ConstRef<Vector<>> traj_coeff, ConstRef<Vector<>> traj_time, double &cost, std::vector<double> &grad);

	void getPositionFromCoeff_v1(Eigen::Vector3d &pos, const Eigen::VectorXf &coeff, const double &time) const;
	void getPositionFromCoeff_v2(Eigen::Vector3d &pos, const Eigen::VectorXf &coeff, float traj_time, const double &time) const;
	void getVelocityFromCoeff_v1(Eigen::Vector3d &vel, const Eigen::VectorXf &coeff, const double &time) const;
	void getAccelerationFromCoeff_v1(Eigen::Vector3d &acc, const Eigen::VectorXf &coeff, const double &time) const;
	
	double getDistanceToBoundary(const double &x, const double &y, const double &z) const;
	void getDistanceAndGradient(Eigen::Vector3d &pos, double &dist, Eigen::Vector3d &grad) const;
	void recaluculateGradient(const double &x, const double &y, const double &z, Eigen::Vector3d &grad) const;
	void getDistancePenalty(const double &d, double &cost, double t, double total_time) const;
	void getDistancePenaltyGradient(const double &d, double &grad, double t, double total_time) const;
private:
	YAML::Node config_;
	std::shared_ptr<sdf_tools::SignedDistanceField> sdf_;
	Eigen::VectorXd boundary_; // [min x, max x, min y max y, min z max z]
	Eigen::Vector3d map_boundary_min_, map_boundary_max_;
	double resolution_;

	//version 2
	int traj_num;
	int poly_order;
	int waypoints_num;

	/** poly5 traj mapping param*/
	Eigen::MatrixXd A_;
	Eigen::MatrixXd C_;
	Eigen::MatrixXd L_;
	Eigen::MatrixXd R_;
	Eigen::MatrixXd Rff_;
	Eigen::MatrixXd Rpp_;
	Eigen::MatrixXd Rpf_;
	Eigen::MatrixXd Rfp_;
	Eigen::VectorXd Time_;

	// params of cost
	double d0;
	double r;
	double alpha;
};

#endif // __GRADIENT_OPTIMIZER_H__