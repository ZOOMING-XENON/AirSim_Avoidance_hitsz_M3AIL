#ifndef __Airsim_Traj_Metric
#define __Airsim_Traj_Metric

#include <ros/ros.h>
#include <visualization_msgs/Marker.h>
#include <geometry_msgs/Point.h>
#include <nav_msgs/Path.h>
#include <nav_msgs/Odometry.h>
#include <std_msgs/Bool.h>
#include <sensor_msgs/Imu.h>
#include <std_msgs/Header.h>

#include <deque>
#include <Eigen/Dense>
#include "airsim_ros_pkgs/TrajMetric.h"

#include <iostream>
#include <string>
#include <vector>

using Eigen::Vector3d;
class Airsim_Traj_Metric
{
public:
    Airsim_Traj_Metric(const ros::NodeHandle &nh);
    void arrived_send(bool is_arrived);
    void imu_cb(const sensor_msgs::ImuConstPtr &imu_msg);
    void odom_cb(const nav_msgs::OdometryConstPtr &odom_data);
    void arrived_cb(const std_msgs::BoolConstPtr &arrived);
    void goal_cb(const geometry_msgs::PoseStampedConstPtr &goal_msg);
private:
    ros::NodeHandle nh_;
    ros::Subscriber goal_sub_;
    ros::Subscriber imu_sub_;
    ros::Subscriber odom_sub_;
    ros::Subscriber arrived_sub_;

    ros::Publisher arrived_pub_;
    ros::Publisher path_pub_;
    ros::Publisher metric_pub_;
    std::vector<nav_msgs::Path> odom_path_;

    bool is_init=false;
    bool in_record=false;
    ros::Time start_time;
    double path_length;
    double max_speed;
    double min_speed;

    double max_accel;
    double min_accel;

    double max_jerk;
    double min_jerk;
    double jerk;
    double jerk_2;

    double max_snap;
    double min_snap;
    double snap;
    double snap_2;

    bool need_judge_ = false;
    double goal_height_ = 2.0;
    double goal_threshold_ = 4.0;
    std::vector<double> goal_pos_ = {0.0, 0.0, 0.0};

    double dt_;
    double odom_last_ = -1.0;
    std::deque<Vector3d> buffer_;
    geometry_msgs::Point last_pos;

    Vector3d computeJerk(const Vector3d& f_m2,
                         const Vector3d& f_m1,
                         const Vector3d& f_p1,
                         const Vector3d& f_p2,
                         double dt) {
        return (f_m2 - 2.0 * f_m1 + 2.0 * f_p1 - f_p2) / (2.0 * dt * dt * dt);
    }

    Vector3d computeSnap(const Vector3d& f_m2,
                         const Vector3d& f_m1,
                         const Vector3d& f_0,
                         const Vector3d& f_p1,
                         const Vector3d& f_p2,
                         double dt) {
        return (f_p2 - 4.0 * f_p1 + 6.0 * f_0 - 4.0 * f_m1 + f_m2) / (dt * dt * dt * dt);
    }
};

#endif
