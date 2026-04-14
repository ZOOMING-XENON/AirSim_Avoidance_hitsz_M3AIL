#ifndef __CTL_PARAMS_H
#define __CTL_PARAMS_H

#include "ros/ros.h"

class Parameter_t
{
public:
	struct Gain
	{
		double Kp0, Kp1, Kp2;
		double Kv0, Kv1, Kv2;
		double Kvi0, Kvi1, Kvi2;
		double Ka0, Ka1, Ka2;
		double Kyaw;
		double Krp;
	};

	struct Hover
	{
		bool use_hov_percent_kf;

		double percent_lower_limit;
		double percent_higher_limit;
	};

	struct MsgTimeout
	{
		double odom;
		double rc;
		double cmd;
		double imu;
	};
	struct attitude_constraint
	{
		bool use_constraint;
		double max_roll; // degree
		double max_pitch; // degree
		double max_yaw_rate; // degree/s
	};

	Gain hover_gain, track_gain;
	Hover hover;
	MsgTimeout msg_timeout;
	attitude_constraint ypr_constraint;

	double mass;
	double gra;
	double hov_percent;
	double full_thrust;
	double full_thrust_normalized; // normalized thrust, 1.0 means full thrust

	double ctrl_rate;
	bool use_body_rate_control;

	Parameter_t();
	void config_from_ros_handle(const ros::NodeHandle &nh);
	void init();
	void config_full_thrust(double hov);

private:
	template <typename TName, typename TVal>
	void read_essential_param(const ros::NodeHandle &nh, const TName &name, TVal &val)
	{
		if (nh.getParam(name, val))
		{
			// pass
		}
		else
		{
			ROS_ERROR_STREAM("Read param: " << name << " failed.");
			ROS_BREAK();
		}
	};
};

#endif