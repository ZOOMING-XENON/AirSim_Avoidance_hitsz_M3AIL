#ifndef __AIRSIM_ROS_WRAPPER
#define __AIRSIM_ROS_WRAPPER

#include "common/common_utils/StrictMode.hpp"
STRICT_MODE_OFF
#ifndef RPCLIB_MSGPACK
#define RPCLIB_MSGPACK clmdep_msgpack
#endif // !RPCLIB_MSGPACK
#include "rpc/rpc_error.h"
STRICT_MODE_ON

#include "ros/ros.h"
#include <ros/console.h>
#include <ros/callback_queue.h>

#include <airsim_ros_pkgs/GimbalAngleEulerCmd.h>
#include <airsim_ros_pkgs/GimbalAngleQuatCmd.h>
#include <airsim_ros_pkgs/GPSYaw.h>
#include <airsim_ros_pkgs/Land.h>
#include <airsim_ros_pkgs/LandGroup.h>
#include <airsim_ros_pkgs/Reset.h>
#include <airsim_ros_pkgs/Takeoff.h>
#include <airsim_ros_pkgs/TakeoffGroup.h>
#include <airsim_ros_pkgs/VelCmd.h>
#include <airsim_ros_pkgs/VelCmdGroup.h>
#include <airsim_ros_pkgs/CarControls.h>
#include <airsim_ros_pkgs/CarState.h>
#include <airsim_ros_pkgs/Environment.h>
#include <airsim_ros_pkgs/Altimeter.h>

#include <sensor_msgs/Imu.h>
#include <sensor_msgs/Image.h>
#include <sensor_msgs/NavSatFix.h>
#include <sensor_msgs/MagneticField.h>
#include <sensor_msgs/Range.h>
#include <sensor_msgs/CameraInfo.h>
#include <sensor_msgs/PointCloud2.h>
#include <sensor_msgs/image_encodings.h>
#include <sensor_msgs/distortion_models.h>

#include <image_transport/image_transport.h>
#include <geometry_msgs/PoseStamped.h>
#include <geometry_msgs/TransformStamped.h>
#include <geometry_msgs/Twist.h>
#include <mavros_msgs/State.h>
#include <mavros_msgs/AttitudeTarget.h>
#include <mavros_msgs/SetMode.h>
#include <nav_msgs/Path.h>
#include <nav_msgs/Odometry.h>
#include <visualization_msgs/Marker.h>
#include <visualization_msgs/MarkerArray.h>

#include <tf2/LinearMath/Matrix3x3.h>
#include <tf2/LinearMath/Quaternion.h>
#include <tf2_geometry_msgs/tf2_geometry_msgs.h>
#include <tf2_ros/static_transform_broadcaster.h>
#include <tf2_ros/transform_broadcaster.h>
#include <tf2_ros/transform_listener.h>
#include <tf2/convert.h>

#include "sensors/SensorBase.hpp"
#include "sensors/imu/ImuBase.hpp"
#include "common/AirSimSettings.hpp"
#include "vehicles/multirotor/api/MultirotorRpcLibClient.hpp"

#include <chrono>
#include <memory>
#include <math.h>
#include <iostream>
#include <unordered_map>
#include <unordered_set>
#include <opencv2/opencv.hpp>
#include <cv_bridge/cv_bridge.h>

#ifndef DEG2RAD
#define DEG2RAD(x) ((x) * M_PI / 180.0)
#endif
#ifndef RAD2DEG
#define RAD2DEG(x) ((x) * 180.0 / M_PI)
#endif

typedef msr::airlib::ImageCaptureBase::ImageRequest ImageRequest;
typedef msr::airlib::ImageCaptureBase::ImageResponse ImageResponse;
typedef msr::airlib::ImageCaptureBase::ImageType ImageType;
typedef msr::airlib::SensorBase::SensorType SensorType;
typedef msr::airlib::AirSimSettings::CaptureSetting CaptureSetting;
typedef msr::airlib::AirSimSettings::VehicleSetting VehicleSetting;
typedef msr::airlib::AirSimSettings::CameraSetting CameraSetting;
typedef msr::airlib::AirSimSettings::LidarSetting LidarSetting;

struct VelCmd
{
    double x;
    double y;
    double z;
    msr::airlib::DrivetrainType drivetrain;
    msr::airlib::YawMode yaw_mode;
    std::string vehicle_name;
};
class AirsimROSWrapper
{
public:
    ros::AsyncSpinner img_async_spinner_;
    ros::AsyncSpinner lidar_async_spinner_;
    bool is_used_lidar_timer_cb_queue_ = false;
    bool is_used_img_timer_cb_queue_ = false;

    AirsimROSWrapper(const ros::NodeHandle &nh, const ros::NodeHandle &nh_private, const std::string &host_ip);
    ~AirsimROSWrapper() {};
    void initialize_ros();
    void initialize_params();
    void initialize_airsim();
    void initialize_vehicles();
    void initialize_airsim_pid(const std::string &vehicle_name_);

private:
    struct SensorPublisher
    {
        SensorType sensor_type;
        std::string sensor_name;
        ros::Publisher publisher;
    };
    class VehicleROS
    {
    public:
        virtual ~VehicleROS() {}
        std::string vehicle_name;
        // All things ROS
        ros::Publisher odom_local_pub;
        std::vector<SensorPublisher> sensor_pubs;
        // handle lidar seperately for max performance as data is collected on its own thread/callback
        std::vector<SensorPublisher> lidar_pubs;
        nav_msgs::Odometry curr_odom;
        std::vector<geometry_msgs::TransformStamped> static_tf_msg_vec;
        ros::Time stamp;
        std::string odom_frame_id;
    };
    class MultiRotorROS : public VehicleROS
    {
    public:
        // State
        msr::airlib::MultirotorState curr_drone_state;
        msr::airlib::Kinematics::State truth_state;

        ros::Subscriber vel_cmd_body_frame_sub;
        ros::Subscriber vel_cmd_world_frame_sub;
        ros::Subscriber rpy_cmd_sub;

        ros::ServiceServer takeoff_srvr;
        ros::ServiceServer land_srvr;

        bool has_vel_cmd;
        VelCmd vel_cmd;
    };
    std::vector<std::string> vehicle_list_;
    std::vector<std::string> camera_list_;
    std::unordered_map<std::string, std::unique_ptr<MultiRotorROS>> vehicle_name_ptr_map_;
    static const std::unordered_map<int, std::string> image_type_int_to_string_map_;
    // callback
    void img_response_timer_cb(const ros::TimerEvent &event); // update images from airsim_client_ every nth sec
    void drone_state_timer_cb(const ros::TimerEvent &event);  // update drone state from airsim_client_ every nth sec
    // Airsim control
    void vel_cmd_world_frame_cb(const airsim_ros_pkgs::VelCmd::ConstPtr &msg, const std::string &vehicle_name);
    void vel_cmd_body_frame_cb(const airsim_ros_pkgs::VelCmd::ConstPtr &msg, const std::string &vehicle_name);
    void rpy_thrust_cmd_cb(const mavros_msgs::AttitudeTarget::ConstPtr& attitude_cmd_msg, const std::string& vehicle_name_);
    // Airsim data wrapper
    msr::airlib::Pose get_airlib_pose(const float &x, const float &y, const float &z, const msr::airlib::Quaternionr &airlib_quat) const;
    tf2::Quaternion get_tf2_quat(const msr::airlib::Quaternionr &airlib_quat) const;
    msr::airlib::Quaternionr get_airlib_quat(const geometry_msgs::Quaternion &geometry_msgs_quat) const;
    msr::airlib::Quaternionr get_airlib_quat(const tf2::Quaternion &tf2_quat) const;
    nav_msgs::Odometry get_odom_msg_from_multirotor_state(const msr::airlib::MultirotorState &drone_state) const;
    nav_msgs::Odometry get_odom_msg_from_truth_state(const msr::airlib::Kinematics::State &truth_state) const;
    sensor_msgs::ImagePtr get_img_msg_from_response(const ImageResponse &img_response, const ros::Time curr_ros_time, const std::string frame_id);
    sensor_msgs::ImagePtr get_depth_img_msg_from_response(const ImageResponse &img_response, const ros::Time curr_ros_time, const std::string frame_id);
    sensor_msgs::Imu get_imu_msg_from_airsim(const msr::airlib::ImuBase::Output &imu_data) const;
    sensor_msgs::Range get_range_from_airsim(const msr::airlib::DistanceSensorData &dist_data) const;
    sensor_msgs::PointCloud2 get_lidar_msg_from_airsim(const msr::airlib::LidarData &lidar_data, const std::string &vehicle_name) const;
    sensor_msgs::NavSatFix get_gps_msg_from_airsim(const msr::airlib::GpsBase::Output &gps_data) const;
    sensor_msgs::MagneticField get_mag_msg_from_airsim(const msr::airlib::MagnetometerBase::Output &mag_data) const;
    // ROS tf broadcasters
    void publish_camera_tf(const ImageResponse &img_response, const ros::Time &ros_time, const std::string &frame_id, const std::string &child_frame_id);
    void publish_odom_tf(const nav_msgs::Odometry &odom_msg);
    // camera helper methods
    void process_and_publish_img_response(const std::vector<ImageResponse> &img_response_vec, const int img_response_idx, const std::string &vehicle_name);
    sensor_msgs::CameraInfo generate_cam_info(const std::string &camera_name, const std::string &vehicle_name, float width, float height) const;
    cv::Mat manual_decode_depth(const ImageResponse &img_response) const;
    // sensor helper methods
    void process_and_publish_vehicle_state();
    // simulation time utility
    ros::Time airsim_timestamp_to_ros(const msr::airlib::TTimePoint &stamp) const;
    ros::Time chrono_timestamp_to_ros(const std::chrono::system_clock::time_point &stamp) const;
    // tf2 transform
    void update_and_publish_static_transforms(VehicleROS *vehicle_ros);
    // calcu camera info
    static float hfov2vfov(float hfov, float img_h, float img_w)
    {
        float aspect = float(img_h) / float(img_w);
        float vfov = 2. * std::atan(std::tan(hfov / 2.) * aspect);
        return vfov;
    }
    // airsim draw_line
    ros::Subscriber odom_sub_;
    ros::Subscriber traj_sub_;
    void draw_odom_lines_cb(const nav_msgs::Path::ConstPtr &odom_msg);
    void draw_traj_lines_cb(const visualization_msgs::MarkerArray::ConstPtr& msg);

    ros::NodeHandle nh_;
    ros::NodeHandle nh_private_;

    bool is_vulkan_;
    std::string host_ip_;
    std::unique_ptr<msr::airlib::MultirotorRpcLibClient> airsim_client_ = nullptr;
    // for multi-thread processing
    msr::airlib::RpcLibClientBase airsim_client_images_;
    msr::airlib::RpcLibClientBase airsim_client_lidar_;
    ros::CallbackQueue img_timer_cb_queue_;
    ros::CallbackQueue lidar_timer_cb_queue_;
    double take_off_height_;
    double update_airsim_state_every_n_sec_, update_airsim_img_response_every_n_sec_, airsim_control_duration_;
    // for publish camera imgs
    typedef std::pair<std::vector<ImageRequest>, std::string> airsim_img_request_vehicle_name_pair;
    std::vector<airsim_img_request_vehicle_name_pair> airsim_img_request_vehicle_name_pair_vec_;
    std::vector<image_transport::Publisher> image_pub_vec_;
    std::vector<ros::Publisher> cam_info_pub_vec_;
    // ROS tf
    bool isNED_;
    const std::string AIRSIM_FRAME_ID = "world_ned";
    const std::string ROS_FRAME_ID = "world_ros";
    std::string world_frame_id_ = AIRSIM_FRAME_ID;
    const std::string AIRSIM_ODOM_FRAME_ID = "odom_local_ned";
    const std::string ROS_ODOM_FRAME_ID = "odom_local_ros"; // x->front(North) y->left(West) z->up
    std::string odom_frame_id_ = AIRSIM_ODOM_FRAME_ID;
    tf2_ros::TransformBroadcaster tf_broadcaster_;
    tf2_ros::StaticTransformBroadcaster static_tf_pub_;
    // Timer to sub and pub
    ros::Timer airsim_img_response_timer_;
    ros::Timer airsim_control_update_timer_;
    std::vector<sensor_msgs::CameraInfo> camera_info_msg_vec_;
    ros::Subscriber rpy_thrust_sub_;
};

#endif