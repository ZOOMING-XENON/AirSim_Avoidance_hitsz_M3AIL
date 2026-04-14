#include <ros/ros.h>
#include <quadrotor_msgs/PositionCommand.h>
#include <iostream>

#include "uav_utils/utils.h"
#include "Eigen/Dense"
bool almostZero(const double value) { return fabs(value) < 0.001; }
Eigen::Quaterniond computeDesiredAttitude(
    const Eigen::Vector3d &desired_acceleration, const double reference_heading,
    const Eigen::Quaterniond &attitude_estimate)
{
    std::cout << "Computing desired attitude with reference heading: " << reference_heading << std::endl;
    std::cout << "Computing desired attitude with desired acceleration: " << desired_acceleration << std::endl;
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
    const Eigen::Quaterniond desired_attitude(R_W_B);
    auto ypr = uav_utils::quaternion_to_ypr(desired_attitude);
    ypr(0) = uav_utils::toDeg(ypr(0));
    ypr(1) = uav_utils::toDeg(ypr(1));
    ypr(2) = uav_utils::toDeg(ypr(2));
    std::cout << "Desired attitude ypr: " << ypr.transpose() << std::endl;
    return desired_attitude;
}

int main(int argc, char **argv)
{
    ros::init(argc, argv, "position_cmd_sender");
    ros::NodeHandle nh;
    ros::Publisher pub = nh.advertise<quadrotor_msgs::PositionCommand>("/position_cmd", 10);
    // Eigen::Vector3d desired_acceleration{2, -2, 2};
    // Eigen::Vector3d gravity{0, 0, 9.8};
    // desired_acceleration = desired_acceleration + gravity; // add gravity to desired acceleration
    // double reference_heading = 0.0;
    // Eigen::Quaterniond attitude_estimate{1, 0, 0, 0};
    // Eigen::Quaterniond desired_attitude = computeDesiredAttitude(desired_acceleration, reference_heading, attitude_estimate);

    quadrotor_msgs::PositionCommand cmd;
    cmd.velocity.x = 0;
    cmd.velocity.y = 0;
    cmd.velocity.z = 0;
    cmd.acceleration.x = 0;
    cmd.acceleration.y = 0;
    cmd.acceleration.z = 0;
    cmd.jerk.x = 0;
    cmd.jerk.y = 0;
    cmd.jerk.z = 0;
    cmd.kx[0] = 0;
    cmd.kx[1] = 0;
    cmd.kx[2] = 0;
    cmd.kv[0] = 0;
    cmd.kv[1] = 0;
    cmd.kv[2] = 0;
    cmd.trajectory_id = 1;
    cmd.trajectory_flag = quadrotor_msgs::PositionCommand::TRAJECTORY_STATUS_READY;
    ros::Rate rate(10);
    while (ros::ok())
    {
        std::cout << "input x y z yaw:" << std::endl;
        if (!(std::cin >> cmd.position.x >> cmd.position.y >> cmd.position.z >> cmd.yaw))
        {
            break;
        }
        cmd.header.stamp = ros::Time::now();
        pub.publish(cmd);
        rate.sleep();
        ros::spinOnce();
    }
    return 0;
}
