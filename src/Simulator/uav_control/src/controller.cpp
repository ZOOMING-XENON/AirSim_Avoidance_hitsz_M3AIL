#include "controller.h"

Controller::Controller(Parameter_t &param_) : param(param_)
{
	config_gain(param.track_gain);
}
// ---- begin use attitude control ----
void Controller::attitude_control_update(const Desired_State_t &des, const Odom_Data_t &odom, Controller_Output_t &u)
{
	using namespace Eigen;
	using namespace uav_utils;
	Controller_Output_t reference_inputs;
	Eigen::Vector3d drag_accelerations = Eigen::Vector3d::Zero();

	Vector3d e_p, e_v, F_des;
	double e_yaw = 0.0;
	if (des.v(0) != 0.0 || des.v(1) != 0.0 || des.v(2) != 0.0) // only integration when all velocities are zero
	{
		// ROS_INFO("Reset integration");
		int_e_v.setZero();
	}
	double yaw_curr = get_yaw_from_quaternion(odom.q);
	double yaw_des = des.yaw;
	Matrix3d wRc = rotz(yaw_curr);
	Matrix3d cRw = wRc.transpose();
	// position control
	e_p = des.p - odom.p;
	Eigen::Vector3d u_p = wRc * Kp * cRw * e_p;
	u.des_v_real = des.v + u_p; // For estimating hover percent
	// velocity control
	e_v = des.v + u_p - odom.v;
	Eigen::Vector3d u_v_p = wRc * Kv * cRw * e_v;
	// velocity integration
	const std::vector<double> integration_enable_limits = {0.1, 0.1, 0.1};
	for (size_t k = 0; k < 3; ++k)
	{
		if (std::fabs(e_v(k)) < 0.2)
		{
			int_e_v(k) += e_v(k) * 1.0 / 50.0;
		}
	}
	const std::vector<double> integration_output_limits = {0.4, 0.4, 0.4};
	Eigen::Vector3d u_v_i = wRc * Kvi * cRw * int_e_v;
	for (size_t k = 0; k < 3; ++k)
	{
		if (std::fabs(u_v_i(k)) > integration_output_limits[k])
		{
			uav_utils::limit_range(u_v_i(k), integration_output_limits[k]);
			// ROS_INFO("Integration saturate for axis %zu, value=%.3f", k, u_v_i(k));
		}
	}
	// acceleration control
	Eigen::Vector3d u_v = u_v_p + u_v_i;
	e_yaw = yaw_des - yaw_curr;
	while (e_yaw > M_PI)
		e_yaw -= (2 * M_PI);
	while (e_yaw < -M_PI)
		e_yaw += (2 * M_PI);
	double u_yaw = Kyaw * e_yaw;
	F_des = u_v * param.mass +
			Vector3d(0, 0, param.mass * param.gra) + Ka * param.mass * des.a;
	F_des -= drag_accelerations * param.mass;
	// compute the desired thrust
	Matrix3d wRb_odom = odom.q.toRotationMatrix();
	Vector3d z_b_curr = wRb_odom.col(2);
	double u1 = F_des.dot(z_b_curr);
	double fullparam = param.full_thrust_normalized;
	u.thrust = u1 / param.full_thrust;
	if (u.thrust >= fullparam)
		ROS_WARN("FULL THRUST");
	u.thrust = u.thrust >= fullparam ? fullparam : u.thrust;
	// compute the desired attitude
	const Eigen::Quaterniond desired_attitude = computeDesiredAttitude(F_des / param.mass, des.yaw, odom.q);
	u.orientation = desired_attitude;
}
// ----  end use attitude control   ----

// ---- begin use body rate control ----
void Controller::bodyrate_control_update(
	const Desired_State_t &des,
	const Odom_Data_t &odom,
	Controller_Output_t &u)
{
	using namespace Eigen;
	using namespace uav_utils;
	Controller_Output_t reference_inputs;
	Eigen::Vector3d drag_accelerations = Eigen::Vector3d::Zero();
	reference_inputs = computeNominalReferenceInputs(des, odom); // only consider the acceleration

	Vector3d e_p, e_v, F_des;
	double e_yaw = 0.0;
	if (des.v(0) != 0.0 || des.v(1) != 0.0 || des.v(2) != 0.0) // only integration when all velocities are zero
	{
		// ROS_INFO("Reset integration");
		int_e_v.setZero();
	}
	double yaw_curr = get_yaw_from_quaternion(odom.q);
	double yaw_des = des.yaw;
	Matrix3d wRc = rotz(yaw_curr);
	Matrix3d cRw = wRc.transpose();
	// position control
	e_p = des.p - odom.p;
	Eigen::Vector3d u_p = wRc * Kp * cRw * e_p;
	// velocity control
	u.des_v_real = des.v + u_p; // For estimating hover percent
	e_v = des.v + u_p - odom.v;
	Eigen::Vector3d u_v_p = wRc * Kv * cRw * e_v;
	// velocity intergration
	const std::vector<double> integration_enable_limits = {0.1, 0.1, 0.1};
	for (size_t k = 0; k < 3; ++k)
	{
		if (std::fabs(e_v(k)) < 0.2)
		{
			int_e_v(k) += e_v(k) * 1.0 / 50.0;
		}
	}
	Eigen::Vector3d u_v_i = wRc * Kvi * cRw * int_e_v;
	const std::vector<double> integration_output_limits = {0.4, 0.4, 0.4};
	for (size_t k = 0; k < 3; ++k)
	{
		if (std::fabs(u_v_i(k)) > integration_output_limits[k])
		{
			uav_utils::limit_range(u_v_i(k), integration_output_limits[k]);
			// ROS_INFO("Integration saturate for axis %zu, value=%.3f", k, u_v_i(k));
		}
	}
	// acceleration control
	Eigen::Vector3d u_v = u_v_p + u_v_i;
	e_yaw = yaw_des - yaw_curr;
	while (e_yaw > M_PI)
		e_yaw -= (2 * M_PI);
	while (e_yaw < -M_PI)
		e_yaw += (2 * M_PI);
	double u_yaw = Kyaw * e_yaw;
	F_des = u_v * param.mass + Vector3d(0, 0, param.mass * param.gra) + Ka * param.mass * des.a;
	F_des -= drag_accelerations * param.mass;

	Matrix3d wRb_odom = odom.q.toRotationMatrix();
	Vector3d z_b_curr = wRb_odom.col(2);
	double u1 = F_des.dot(z_b_curr);
	double fullparam = 0.7;
	u.thrust = u1 / param.full_thrust;
	if (u.thrust >= fullparam)
		ROS_WARN("FULL THRUST");
	u.thrust = u.thrust >= fullparam ? fullparam : u.thrust;
	const Eigen::Quaterniond desired_attitude = computeDesiredAttitude(F_des / param.mass, des.yaw, odom.q);
	// const Eigen::Vector3d feedback_bodyrates = computeFeedBackControlBodyrates(desired_attitude, odom.q);
	// u.roll_rate = reference_inputs.roll_rate + feedback_bodyrates.x();
	// u.pitch_rate = reference_inputs.pitch_rate + feedback_bodyrates.y();
	// u.yaw_rate = reference_inputs.yaw_rate + feedback_bodyrates.z();
	u.roll_rate = reference_inputs.roll_rate;
	u.pitch_rate = reference_inputs.pitch_rate;
	u.yaw_rate = reference_inputs.yaw_rate;
	// ROS_INFO_STREAM("roll_rate: "<<u.roll_rate);
	double limit_rate = 6 * 3.14;
	if (u.roll_rate >= limit_rate)
	{
		// ROS_INFO("ROLL RATE LIMIT!");
	}
	if (u.pitch_rate >= limit_rate)
	{
		// ROS_INFO("pitch_rate_limit!");
	}

	uav_utils::limit_range(u.roll_rate, limit_rate); // 3.0
	uav_utils::limit_range(u.pitch_rate, limit_rate);
	uav_utils::limit_range(u.yaw_rate, 1.5);
}
Eigen::Vector3d Controller::computeRobustBodyXAxis(
	const Eigen::Vector3d &x_B_prototype, const Eigen::Vector3d &x_C,
	const Eigen::Vector3d &y_C,
	const Eigen::Quaterniond &attitude_estimate) const
{
	Eigen::Vector3d x_B = x_B_prototype;
	if (almostZero(x_B.norm()))
	{
		const Eigen::Vector3d x_B_estimated =
			attitude_estimate * Eigen::Vector3d::UnitX();
		const Eigen::Vector3d x_B_projected =
			x_B_estimated - (x_B_estimated.dot(y_C)) * y_C;
		if (almostZero(x_B_projected.norm()))
		{
			// Not too much intelligent stuff we can do in this case but it should
			// basically never occur
			x_B = x_C;
		}
		else
		{
			x_B = x_B_projected.normalized();
		}
	}
	else
	{
		x_B.normalize();
	}
	return x_B;
}
Eigen::Quaterniond Controller::computeDesiredAttitude(
	const Eigen::Vector3d &desired_acceleration, const double reference_heading,
	const Eigen::Quaterniond &attitude_estimate) const
{
	// desired_acceleration means the desired thrust and is perpendicular to the body frame.
	const Eigen::Quaterniond q_heading = Eigen::Quaterniond(Eigen::AngleAxisd(reference_heading, Eigen::Vector3d::UnitZ()));
	// Compute desired orientation
	const Eigen::Vector3d x_C = q_heading * Eigen::Vector3d::UnitX();
	const Eigen::Vector3d y_C = q_heading * Eigen::Vector3d::UnitY();
	Eigen::Vector3d z_B;
	if (almostZero(desired_acceleration.norm()))
	{
		std::cout << "Desired acceleration is zero, using attitude estimate." << std::endl;
		z_B = attitude_estimate * Eigen::Vector3d::UnitZ();
	}
	else
	{
		z_B = desired_acceleration.normalized();
	}
	const Eigen::Vector3d x_B_prototype = y_C.cross(z_B);
	const Eigen::Vector3d x_B = x_B_prototype.normalized();
	// const Eigen::Vector3d x_B = computeRobustBodyXAxis(x_B_prototype, x_C, y_C, attitude_estimate);
	const Eigen::Vector3d y_B = (z_B.cross(x_B)).normalized();
	// From the computed desired body axes we can now compose a desired attitude
	const Eigen::Matrix3d R_W_B((Eigen::Matrix3d() << x_B, y_B, z_B).finished());
	// ROS_INFO_STREAM("R_W_B: "<<R_W_B);
	Eigen::Vector3d ypr_ = uav_utils::R_to_ypr(R_W_B);
	if (param.ypr_constraint.use_constraint)
	{
		uav_utils::limit_range(ypr_(1), uav_utils::toRad(param.ypr_constraint.max_pitch));
		uav_utils::limit_range(ypr_(2), uav_utils::toRad(param.ypr_constraint.max_roll));
	}
	// std::cout << "Desired attitude ypr: " << uav_utils::toDeg(ypr_(0)) << ", " << uav_utils::toDeg(ypr_(1)) << ", " << uav_utils::toDeg(ypr_(2)) << std::endl;
	Eigen::Quaterniond desired_attitude;
	desired_attitude = uav_utils::ypr_to_quaternion(ypr_);
	return desired_attitude;
}
Controller_Output_t Controller::computeNominalReferenceInputs(
	const Desired_State_t &reference_state,
	const Odom_Data_t &attitude_estimate) const
{
	using namespace Eigen;
	Controller_Output_t reference_command;
	const Eigen::Quaterniond q_heading = Eigen::Quaterniond(Eigen::AngleAxisd(reference_state.yaw, Eigen::Vector3d::UnitZ()));
	const Eigen::Vector3d x_C = q_heading * Eigen::Vector3d::UnitX();
	const Eigen::Vector3d y_C = q_heading * Eigen::Vector3d::UnitY();
	const Eigen::Vector3d des_acc = reference_state.a + Eigen::Vector3d(0, 0, param.gra);
	// Reference attitude
	const Eigen::Quaterniond q_W_B = computeDesiredAttitude(des_acc, reference_state.yaw, attitude_estimate.q);

	const Eigen::Vector3d x_B = q_W_B * Eigen::Vector3d::UnitX();
	const Eigen::Vector3d y_B = q_W_B * Eigen::Vector3d::UnitY();
	const Eigen::Vector3d z_B = q_W_B * Eigen::Vector3d::UnitZ();

	reference_command.orientation = q_W_B;

	// Reference thrust
	reference_command.normalized_thrust = des_acc.norm();

	// Reference body rates
	if (almostZero(reference_command.normalized_thrust))
	{
		reference_command.roll_rate = 0.0;
		reference_command.pitch_rate = 0.0;
	}
	else
	{
		reference_command.roll_rate = 1.0 / reference_command.normalized_thrust * x_B.dot(reference_state.jerk);
		reference_command.pitch_rate = -1.0 / reference_command.normalized_thrust * y_B.dot(reference_state.jerk);
	}

	if (almostZero((y_C.cross(z_B)).norm()))
	{
		reference_command.yaw_rate = 0.0;
	}
	else
	{
		reference_command.yaw_rate = 1.0 / (y_C.cross(z_B)).norm() * (reference_state.head_rate * x_C.dot(x_B) + reference_command.pitch_rate * y_C.dot(z_B));
	}

	return reference_command;
}

Eigen::Vector3d Controller::computeFeedBackControlBodyrates(const Eigen::Quaterniond &desired_attitude,
															const Eigen::Quaterniond &attitude_estimate)
{
	// Compute the error quaternion
	const Eigen::Quaterniond q_e = attitude_estimate.inverse() * desired_attitude;
	// Compute desired body rates from control error
	Eigen::Vector3d bodyrates;
	double krp = param.track_gain.Krp;
	double kyaw = param.track_gain.Kyaw;

	if (q_e.w() >= 0)
	{
		bodyrates.x() = 2.0 * krp * q_e.x();
		bodyrates.y() = 2.0 * krp * q_e.y();
		bodyrates.z() = 2.0 * kyaw * q_e.z();
	}
	else
	{
		bodyrates.x() = -2.0 * krp * q_e.x();
		bodyrates.y() = -2.0 * krp * q_e.y();
		bodyrates.z() = -2.0 * kyaw * q_e.z();
	}

	return bodyrates;
}

void Controller::publish_ctrl(const Controller_Output_t &u, const ros::Time &stamp)
{
	mavros_msgs::AttitudeTarget msg;

	msg.header.stamp = stamp;
	msg.header.frame_id = std::string("FCU");

	if (param.use_body_rate_control)
	{
		msg.type_mask = mavros_msgs::AttitudeTarget::IGNORE_ATTITUDE;
		msg.body_rate.x = u.pitch_rate;
		msg.body_rate.y = u.roll_rate;
		msg.body_rate.z = u.yaw_rate;
		msg.thrust = u.thrust;
	}
	else
	{
		msg.type_mask = mavros_msgs::AttitudeTarget::IGNORE_PITCH_RATE |
						mavros_msgs::AttitudeTarget::IGNORE_ROLL_RATE |
						mavros_msgs::AttitudeTarget::IGNORE_YAW_RATE;
		msg.orientation.x = u.orientation.x();
		msg.orientation.y = u.orientation.y();
		msg.orientation.z = u.orientation.z();
		msg.orientation.w = u.orientation.w();
		msg.thrust = u.thrust;
	}

	ctrl_FCU_pub.publish(msg);
}