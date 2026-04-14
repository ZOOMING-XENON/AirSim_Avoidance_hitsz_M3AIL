#include "airsim_traj_metric.h"

Airsim_Traj_Metric::Airsim_Traj_Metric(const ros::NodeHandle &nh) : nh_(nh)
{
    path_length = 0;
    std::string imu_topic, odom_topic, path_topic, metirc_topic, arrived_topic, goal_set_topic;
    nh_.getParam("imu_topic", imu_topic);
    nh_.getParam("odom_topic", odom_topic);
    nh_.getParam("path_topic", path_topic);
    nh_.getParam("metirc_topic", metirc_topic);
    nh_.getParam("arrived_topic", arrived_topic);

    nh_.getParam("goal_set_topic", goal_set_topic);
    nh_.getParam("goal_height", goal_height_);
    nh_.getParam("goal_threshold", goal_threshold_);
    nh_.getParam("need_judge", need_judge_);

    nh_.getParam("dt", dt_);

    if (need_judge_)
    {
        arrived_pub_ = nh_.advertise<std_msgs::Bool>(arrived_topic, 1);
    }

    goal_sub_ = nh_.subscribe<geometry_msgs::PoseStamped>(goal_set_topic, 1, &Airsim_Traj_Metric::goal_cb, this);
    imu_sub_ = nh_.subscribe<sensor_msgs::Imu>(imu_topic, 1, &Airsim_Traj_Metric::imu_cb, this);
    odom_sub_ = nh_.subscribe<nav_msgs::Odometry>(odom_topic, 1, &Airsim_Traj_Metric::odom_cb, this);
    arrived_sub_ = nh_.subscribe<std_msgs::Bool>(arrived_topic, 1, &Airsim_Traj_Metric::arrived_cb, this);

    path_pub_ = nh_.advertise<nav_msgs::Path>(path_topic, 1);
    metric_pub_ = nh_.advertise<airsim_ros_pkgs::TrajMetric>(metirc_topic, 1);
}

void Airsim_Traj_Metric::goal_cb(const geometry_msgs::PoseStampedConstPtr &goal_msg)
{
    if (need_judge_)
    {
        goal_pos_[0] = goal_msg->pose.position.x;
        goal_pos_[1] = goal_msg->pose.position.y;
        goal_pos_[2] = this->goal_height_;
        arrived_send(false);
    }
}

void Airsim_Traj_Metric::arrived_send(bool is_arrived)
{
    if (need_judge_)
    {
        std_msgs::Bool arrived_msg;
        arrived_msg.data = is_arrived;
        this->arrived_pub_.publish(arrived_msg);
    }

}

void Airsim_Traj_Metric::imu_cb(const sensor_msgs::ImuConstPtr &imu_msg)
{
    if (this->in_record)
    {
        double ax = imu_msg->linear_acceleration.x;
        double ay = -imu_msg->linear_acceleration.y;
        double az = -imu_msg->linear_acceleration.z - 9.81; // remove gravity
        double a_norm = std::sqrt(ax * ax + ay * ay + az * az);
        if (a_norm > this->max_accel)
        {
            this->max_accel = a_norm;
        }
        if (a_norm < this->min_accel)
        {
            this->min_accel = a_norm;
        }
    }
}
void Airsim_Traj_Metric::odom_cb(const nav_msgs::OdometryConstPtr &odom_msg)
{
    bool jerk_snap_ready = false;
    Vector3d jerk, snap;
    double t_now = odom_msg->header.stamp.toSec();
    if (odom_last_ < 0.0)
    {
        odom_last_ = t_now;
        Vector3d pos(odom_msg->pose.pose.position.x,
                     odom_msg->pose.pose.position.y,
                     odom_msg->pose.pose.position.z);
        buffer_.push_back(pos);
    }
    else if (t_now - odom_last_ >= this->dt_)
    {
        odom_last_ = t_now;
        Vector3d pos(odom_msg->pose.pose.position.x,
                     odom_msg->pose.pose.position.y,
                     odom_msg->pose.pose.position.z);

        buffer_.push_back(pos);
        if (buffer_.size() > 5)
            buffer_.pop_front();

        if (buffer_.size() == 5)
        {
            jerk_snap_ready = true;
            jerk = computeJerk(buffer_[0], buffer_[1], buffer_[3], buffer_[4], this->dt_);
            snap = computeSnap(buffer_[0], buffer_[1], buffer_[2], buffer_[3], buffer_[4], this->dt_);
        }
    }

    geometry_msgs::PoseStamped ps;
    ps.header = odom_msg->header;
    ps.pose = odom_msg->pose.pose;
    const geometry_msgs::Point &curr_p = ps.pose.position;
    // record the path traj
    if (odom_path_.empty())
    {
        nav_msgs::Path path;
        path.header = odom_msg->header;
        path.poses.push_back(ps);

        odom_path_.push_back(path);
        path_pub_.publish(path);
    }
    else
    {
        nav_msgs::Path &cur_path = odom_path_.back();
        const geometry_msgs::Point &last_p = cur_path.poses.back().pose.position;
        double dx = curr_p.x - last_p.x;
        double dy = curr_p.y - last_p.y;
        double dz = curr_p.z - last_p.z;
        double dist = std::sqrt(dx * dx + dy * dy + dz * dz);
        if (dist > 1)
        {
            cur_path.header.stamp = odom_msg->header.stamp;
            cur_path.poses.push_back(ps);
            path_pub_.publish(cur_path);
        }
        // check if arrived
        if (need_judge_)
        {
            double gx = goal_pos_[0];
            double gy = goal_pos_[1];
            double gz = goal_pos_[2];
            double gdx = curr_p.x - gx;
            double gdy = curr_p.y - gy;
            double gdz = curr_p.z - gz; 
            double gdist = std::sqrt(gdx * gdx + gdy * gdy + gdz * gdz);
            if (gdist < goal_threshold_)
            {
                arrived_send(true); 
            }
        }
    }
    // record the path metric
    if (this->in_record)
    {

        if (this->is_init)
        {
            double dx = curr_p.x - this->last_pos.x;
            double dy = curr_p.y - this->last_pos.y;
            double dz = curr_p.z - this->last_pos.z;
            double dist = std::sqrt(dx * dx + dy * dy + dz * dz);
            path_length += dist;
        }
        double vx = odom_msg->twist.twist.linear.x;
        double vy = odom_msg->twist.twist.linear.y;
        double vz = odom_msg->twist.twist.linear.z;
        double v_norm = std::sqrt(vx * vx + vy * vy + vz * vz);
        if (v_norm > this->max_speed)
        {
            this->max_speed = v_norm;
        }
        if (v_norm < this->min_speed)
        {
            this->min_speed = v_norm;
        }
        if (jerk_snap_ready)
        {
            this->jerk = jerk.norm();
            this->snap = snap.norm();
            if (this->jerk > this->max_jerk)
            {
                this->max_jerk = this->jerk;
            }
            if (this->jerk < this->min_jerk)
            {
                this->min_jerk = this->jerk;
            }
            if (this->snap > this->max_snap)
            {
                this->max_snap = this->snap;
            }
            if (this->snap < this->min_snap)
            {
                this->min_snap = this->snap;
            }
            this->jerk_2 += this->jerk * this->jerk * this->dt_;
            this->snap_2 += this->snap * this->snap * this->dt_;
        }
        ros::Duration dt = ros::Time::now() - this->start_time;
        double average_speed = this->path_length / dt.toSec();
        // prepare to publish
        airsim_ros_pkgs::TrajMetric traj_metric;
        traj_metric.header = odom_msg->header;
        traj_metric.average_speed = average_speed;
        traj_metric.time_cost = dt.toSec();

        traj_metric.max_speed = this->max_speed;
        traj_metric.min_speed = this->min_speed;

        traj_metric.max_accel = this->max_accel;
        traj_metric.min_accel = this->min_accel;

        traj_metric.max_jerk = this->max_jerk;
        traj_metric.min_jerk = this->min_jerk;

        traj_metric.max_snap = this->max_snap;
        traj_metric.min_snap = this->min_snap;

        traj_metric.jerk = this->jerk;
        traj_metric.jerk_2 = this->jerk_2;
        traj_metric.snap = this->snap;
        traj_metric.snap_2 = this->snap_2;

        traj_metric.now_speed = v_norm;
        traj_metric.path_length = this->path_length;
        traj_metric.speed_dir.x = vx / v_norm;
        traj_metric.speed_dir.y = vy / v_norm;
        traj_metric.speed_dir.z = vz / v_norm;
        metric_pub_.publish(traj_metric);
        // update the last pos
        this->last_pos.x = curr_p.x;
        this->last_pos.y = curr_p.y;
        this->last_pos.z = curr_p.z;
        this->is_init = true;
    }
}
void Airsim_Traj_Metric::arrived_cb(const std_msgs::BoolConstPtr &arrived)
{
    bool is_arrived = arrived->data;
    if (is_arrived)
    {
        this->in_record = false;
        this->is_init = false;
    }
    else
    {
        this->in_record = true;
        this->min_speed = 9999;
        this->max_speed = 0;

        this->min_accel = 9999;
        this->max_accel = 0;

        this->max_jerk = 0;
        this->min_jerk = 9999;

        this->max_snap = 0;
        this->min_snap = 9999;

        this->jerk_2 = 0;
        this->snap_2 = 0;

        this->odom_last_ = -1.0;
        this->buffer_.clear();
        this->path_length = 0;
        this->start_time = ros::Time::now();
    }
}
int main(int argc, char **argv)
{
    ros::init(argc, argv, "airsim_traj_visualizer");
    ros::NodeHandle nh("~");
    Airsim_Traj_Metric airsim_vis_traj(nh);
    ros::spin();
    return 0;
}
