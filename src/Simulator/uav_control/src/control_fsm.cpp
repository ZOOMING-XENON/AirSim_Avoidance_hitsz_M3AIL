#include "control_fsm.h"

CtrlFSM::CtrlFSM(Parameter_t& param_, Controller& controller_):
	param(param_), controller(controller_)
{
	state = MANUAL_CTRL;
	hover_pose.setZero();
}
void CtrlFSM::process()
{
    ros::Time now_time = ros::Time::now();
	Controller_Output_t u;
    Desired_State_t des;
	des.p = cmd_data.p;
	des.v = cmd_data.v;
	des.a = cmd_data.a;
	des.jerk = cmd_data.jerk;
	des.yaw = cmd_data.yaw;
	des.head_rate = cmd_data.head_rate;
    if(param.use_body_rate_control){
        controller.bodyrate_control_update(des, odom_data, u);
    }else{
        controller.attitude_control_update(des, odom_data, u);
    }
    controller.publish_ctrl(u, now_time);
}
void CtrlFSM::set_hov_with_odom()
{
    hover_pose.head<3>() = odom_data.p;
    hover_pose(3) = get_yaw_from_odom();
}
double CtrlFSM::get_yaw_from_odom()
{
	return uav_utils::get_yaw_from_quaternion(odom_data.q); // xyz外旋
}

bool CtrlFSM::is_init()
{
    return (odom_data.odom_init && imu_data.imu_init && cmd_data.cmd_init);
}
bool CtrlFSM::rc_is_received(const ros::Time &now_time)
{
    return (now_time - rc_data.rcv_stamp).toSec() < param.msg_timeout.rc;
}

bool CtrlFSM::cmd_is_received(const ros::Time &now_time)
{
    return (now_time - cmd_data.rcv_stamp).toSec() < param.msg_timeout.cmd;
}

bool CtrlFSM::odom_is_received(const ros::Time &now_time)
{
    return (now_time - odom_data.rcv_stamp).toSec() < param.msg_timeout.odom;
}

bool CtrlFSM::imu_is_received(const ros::Time &now_time)
{
    return (now_time - imu_data.rcv_stamp).toSec() < param.msg_timeout.imu;
}
void CtrlFSM::publish_trigger(const nav_msgs::Odometry &odom_msg)
{
    geometry_msgs::PoseStamped msg;
    msg.header.frame_id = "world";
    msg.pose = odom_msg.pose.pose;

    traj_start_trigger_pub.publish(msg);
}