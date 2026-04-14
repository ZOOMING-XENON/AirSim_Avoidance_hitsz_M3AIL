#include "gradient_optimizer/gradient_optimizer.h"

void print_slice(const std::vector<double> &grad, std::size_t start, std::size_t end)
{
	if (start >= grad.size())
		return;
	end = std::min(end, grad.size());
	for (std::size_t i = start; i < end; i++)
	{
		std::cout << grad[i] << " ";
	}
	std::cout << std::endl;
}

GradientOptimizer::GradientOptimizer(const YAML::Node &config) : config_(config) {}
void GradientOptimizer::setSignedDistanceField(std::shared_ptr<sdf_tools::SignedDistanceField> sdf, double resolution)
{
	this->sdf_ = sdf;
	this->resolution_ = resolution;

	this->alpha = config_["alpha"].as<double>();
	this->d0 = config_["d0"].as<double>();
	this->r = config_["r"].as<double>();
	int version = config_["version"].as<int>();
	if (version == 2)
	{
		this->traj_num = config_["traj_num"].as<int>();
		this->poly_order = config_["poly_order"].as<int>();
		this->waypoints_num = config_["waypoints_num"].as<int>();
	}
}
void GradientOptimizer::constrains(double &n, double min, double max) const
{
	if (n > max)
		n = max - this->resolution_;
	else if (n < min)
		n = min;
}
void GradientOptimizer::getCostAndGradient_v1(ConstRef<Vector<>> traj_coeff, float traj_time, double &cost, std::vector<double> &grad)
{
	TrajGenerator generator;
	generator.QPGeneration(traj_time);
	this->L_ = generator.getL();

	double cost_colli = 0;
	double g_traj_time = 0;
	Eigen::MatrixXd g_colli = Eigen::MatrixXd::Zero(3, 6);
	{
		// collision cost.
		Eigen::MatrixXd Ldp(6, 3);
		Ldp = L_.block(0, 3, 6, 3);
		// discrete time step
		double dt = traj_time / 30.0;
		for (double t = 1e-3; t < traj_time; t += dt)
		{
			// get position
			Eigen::Vector3d pos;

			getPositionFromCoeff_v1(pos, traj_coeff, t);
			// get information from signed distance field
			double dist = 0, gd = 0, cd = 0;
			Eigen::Vector3d pos_grad;
			getDistanceAndGradient(pos, dist, pos_grad);
			getDistancePenalty(dist, cd, t, traj_time);
			getDistancePenaltyGradient(dist, gd, t, traj_time);
			// time Matrix T
			Eigen::MatrixXd T(1, 6);
			getTimeMatrix(t, T, 5);
			cost_colli += cd * dt;
			for (int k = 0; k < 3; k++)
			{
				g_colli.row(k) = g_colli.row(k) + (gd * pos_grad(k) * T) * dt;
				g_traj_time = g_traj_time + (gd * pos_grad(k)) * 1.0 / 30;
			}
		}
	}
	cost = cost_colli;
	grad.resize(3 * 6 + 1);
	for (int i = 0; i < 3; ++i)
	{
		grad[0 + i * 6] = g_colli(i, 0);
		grad[1 + i * 6] = g_colli(i, 1);
		grad[2 + i * 6] = g_colli(i, 2);
		grad[3 + i * 6] = g_colli(i, 3);
		grad[4 + i * 6] = g_colli(i, 4);
		grad[5 + i * 6] = g_colli(i, 5);
	}
	grad[18] = g_traj_time;
}

void GradientOptimizer::getCostAndGradient_v2(ConstRef<Vector<>> traj_coeff, ConstRef<Vector<>> traj_time, double &cost, std::vector<double> &grad)
{
	// traj_coeff: [waypoints_num*3*(P+1)]
	double cost_colli = 0;

	const int rows = waypoints_num;
	const int cols = (this->poly_order + 1) * 3;
	const int num_coeffs_per_axis = this->poly_order + 1;
	const int num_coeffs_per_waypoints = 3 * num_coeffs_per_axis;

	assert(traj_coeff.size() == rows * cols);
	Eigen::Map<const Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> coeff_mat(traj_coeff.data(), rows, cols);

	Eigen::MatrixXd g_colli = Eigen::MatrixXd::Zero(rows, cols);
	Eigen::VectorXd g_traj_time = Eigen::VectorXd::Zero(rows);
	// Eigen::Vector3d pos;
	// getPositionFromCoeff_v2(pos, coeff_mat.row(0), traj_time(0), 10);
	// std::cout << pos.transpose() << std::endl;
	for (int segment = 0; segment < this->waypoints_num; segment++)
	{
		// discrete time step
		float segment_time = traj_time(segment);
		double dt = segment_time / 30.;
		int index = 0;
		for (double t = 1e-3; t < segment_time; t += dt)
		{
			// get position
			Eigen::Vector3d pos;

			getPositionFromCoeff_v2(pos, coeff_mat.row(segment), segment_time, t);
			// get information from signed distance field
			double dist = 0, gd = 0, cd = 0;
			Eigen::Vector3d pos_grad;
			getDistanceAndGradient(pos, dist, pos_grad);
			getDistancePenalty(dist, cd, t, segment_time);
			getDistancePenaltyGradient(dist, gd, t, segment_time);
			// time Matrix T
			Eigen::MatrixXd T(1, this->poly_order);
			getTimeMatrix(t, T, this->poly_order);

			cost_colli += cd * dt;
			for (int k = 0; k < 3; k++)
			{
				g_colli.row(segment).segment(k * (this->poly_order + 1), this->poly_order + 1) += (gd * pos_grad(k) * T) * dt;
				g_traj_time[segment] += cd / 30.;
			}
			index++;
		}
	}
	cost = cost_colli;
	grad.resize(waypoints_num * (this->poly_order + 1) * 3 + waypoints_num);
	for (int i = 0; i < this->waypoints_num; ++i)
		for (int j = 0; j < 3; ++j)
			for (int k = 0; k < num_coeffs_per_axis; k++)
			{
				int index = i * num_coeffs_per_waypoints + j * num_coeffs_per_axis + k;
				grad[index] = g_colli(i, j * num_coeffs_per_axis + k);
			}
	int start_index = this->waypoints_num * num_coeffs_per_waypoints;
	for (int i = 0; i < this->waypoints_num; ++i)
		grad[start_index + i] = g_traj_time(i);
	// print_slice(grad, 0, 24);
	// std::cout << g_colli << std::endl;
}

// get position from coefficient
void GradientOptimizer::getPositionFromCoeff_v1(Eigen::Vector3d &pos, const Eigen::VectorXf &coeff, const double &time) const
{
	double t = time;
	float x = coeff(0) + coeff(1) * t + coeff(2) * pow(t, 2) + coeff(3) * pow(t, 3) + coeff(4) * pow(t, 4) + coeff(5) * pow(t, 5);
	float y = coeff(6) + coeff(7) * t + coeff(8) * pow(t, 2) + coeff(9) * pow(t, 3) + coeff(10) * pow(t, 4) + coeff(11) * pow(t, 5);
	float z = coeff(12) + coeff(13) * t + coeff(14) * pow(t, 2) + coeff(15) * pow(t, 3) + coeff(16) * pow(t, 4) + coeff(17) * pow(t, 5);

	pos(0) = x;
	pos(1) = y;
	pos(2) = z;
}
void GradientOptimizer::getPositionFromCoeff_v2(Eigen::Vector3d &pos, const Eigen::VectorXf &coeff, float traj_time, const double &time) const
{
	const double t = time;

	const double t2 = t * t;
	const double t3 = t2 * t;
	const double t4 = t2 * t2;
	const double t5 = t4 * t;
	const double t6 = t3 * t3;
	const double t7 = t6 * t;

	const double x =
		coeff(0) + coeff(1) * t + coeff(2) * t2 + coeff(3) * t3 +
		coeff(4) * t4 + coeff(5) * t5 + coeff(6) * t6 + coeff(7) * t7;

	const double y =
		coeff(8) + coeff(9) * t + coeff(10) * t2 + coeff(11) * t3 +
		coeff(12) * t4 + coeff(13) * t5 + coeff(14) * t6 + coeff(15) * t7;

	const double z =
		coeff(16) + coeff(17) * t + coeff(18) * t2 + coeff(19) * t3 +
		coeff(20) * t4 + coeff(21) * t5 + coeff(22) * t6 + coeff(23) * t7;

	pos << x, y, z;
}

// get velocity from cofficient
void GradientOptimizer::getVelocityFromCoeff_v1(Eigen::Vector3d &vel, const Eigen::VectorXf &coeff, const double &time) const
{
	double t = time;
	float vx = coeff(1) + 2 * coeff(2) * pow(t, 1) + 3 * coeff(3) * pow(t, 2) + 4 * coeff(4) * pow(t, 3) + 5 * coeff(5) * pow(t, 4);
	float vy = coeff(7) + 2 * coeff(8) * pow(t, 1) + 3 * coeff(9) * pow(t, 2) + 4 * coeff(10) * pow(t, 3) + 5 * coeff(11) * pow(t, 4);
	float vz = coeff(13) + 2 * coeff(14) * pow(t, 1) + 3 * coeff(15) * pow(t, 2) + 4 * coeff(16) * pow(t, 3) + 5 * coeff(17) * pow(t, 4);

	vel(0) = vx;
	vel(1) = vy;
	vel(2) = vz;
}

// get acceleration from coefficient
void GradientOptimizer::getAccelerationFromCoeff_v1(Eigen::Vector3d &acc, const Eigen::VectorXf &coeff, const double &time) const
{
	double t = time;
	float ax = 2 * coeff(2) + 6 * coeff(3) * pow(t, 1) + 12 * coeff(4) * pow(t, 2) + 20 * coeff(5) * pow(t, 3);
	float ay = 2 * coeff(8) + 6 * coeff(9) * pow(t, 1) + 12 * coeff(10) * pow(t, 2) + 20 * coeff(11) * pow(t, 3);
	float az = 2 * coeff(14) + 6 * coeff(15) * pow(t, 1) + 12 * coeff(16) * pow(t, 2) + 20 * coeff(17) * pow(t, 3);

	acc(0) = ax;
	acc(1) = ay;
	acc(2) = az;
}
void GradientOptimizer::getTimeMatrix(const double &t, Eigen::MatrixXd &T, int order) const
{
	T.resize(1, order + 1);
	T.setZero();

	for (int i = 0; i < order + 1; ++i)
	{
		T(0, i) = pow(t, i);
	}
}
void GradientOptimizer::getDistanceAndGradient(Eigen::Vector3d &pos, double &dist, Eigen::Vector3d &grad) const
{
	// get sdf directly from sdf_tools
	Eigen::Vector3d ori_pos = pos;
	constrains(pos(0), map_boundary_min_(0), map_boundary_max_(0));
	constrains(pos(1), map_boundary_min_(1), map_boundary_max_(1));
	constrains(pos(2), map_boundary_min_(2), map_boundary_max_(2));
	std::vector<double> location_gradient_query = this->sdf_->GetGradient(pos(0), pos(1), pos(2), true);
	grad(0) = location_gradient_query[0];
	grad(1) = location_gradient_query[1];
	grad(2) = location_gradient_query[2];
	std::pair<float, bool> location_sdf_query = this->sdf_->GetSafe(pos(0), pos(1), pos(2));
	dist = location_sdf_query.first;

	// update distance and gradient using boundary
	double dtb = getDistanceToBoundary(ori_pos(0), ori_pos(1), ori_pos(2));
	if (dtb < dist)
	{
		dist = dtb;
		recaluculateGradient(ori_pos(0), ori_pos(1), ori_pos(2), grad);
	}
}

double GradientOptimizer::getDistanceToBoundary(const double &x, const double &y, const double &z) const
{
	double dist_x = std::min(x - boundary_(0), boundary_(1) - x);
	double dist_y = std::min(y - boundary_(2), boundary_(3) - y);
	double dist_z = std::min(z - boundary_(4), boundary_(5) - z);
	double dtb = std::min(dist_x, dist_y);
	dtb = std::min(dtb, dist_z);

	return dtb; // > 0 refer in bound; < 0 refer out of bound
}
void GradientOptimizer::setBoundary(Eigen::Vector3d min, Eigen::Vector3d max)
{
	this->map_boundary_min_ = min;
	this->map_boundary_max_ = max;
	boundary_.resize(6);
	boundary_(0) = map_boundary_min_(0);
	boundary_(1) = map_boundary_max_(0);
	boundary_(2) = map_boundary_min_(1);
	boundary_(3) = map_boundary_max_(1);
	boundary_(4) = map_boundary_min_(2);
	boundary_(5) = map_boundary_max_(2);
}

void GradientOptimizer::recaluculateGradient(const double &x, const double &y, const double &z, Eigen::Vector3d &grad) const
{
#define GDTB getDistanceToBoundary
	double r = this->resolution_;
	grad(0) = (10 * (GDTB(x + r, y, z) - GDTB(x - r, y, z)) + 3 * (GDTB(x + r, y + r, z) - GDTB(x - r, y + r, z)) +
			   3 * (GDTB(x + r, y - r, z) - GDTB(x - r, y - r, z))) /
			  (32 * r);
	grad(1) = (10 * (GDTB(x, y + r, z) - GDTB(x, y - r, z)) + 3 * (GDTB(x + r, y + r, z) - GDTB(x + r, y - r, z)) +
			   3 * (GDTB(x - r, y + r, z) - GDTB(x - r, y - r, z))) /
			  (32 * r);
	grad(2) = (10 * (GDTB(x, y, z + r) - GDTB(x, y, z - r)) + 3 * (GDTB(x, y + r, z + r) - GDTB(x, y + r, z - r)) +
			   3 * (GDTB(x, y - r, z + r) - GDTB(x, y - r, z - r))) /
			  (32 * r);
}
inline void GradientOptimizer::getDistancePenalty(const double &d, double &cost, double t, double total_time) const
{
	cost = this->alpha * exp(-(d - this->d0) / this->r) * 2;
}
inline void GradientOptimizer::getDistancePenaltyGradient(const double &d, double &grad, double t, double total_time) const
{
	grad = -(this->alpha / this->r) * exp(-(d - this->d0) / this->r) * 2;
}