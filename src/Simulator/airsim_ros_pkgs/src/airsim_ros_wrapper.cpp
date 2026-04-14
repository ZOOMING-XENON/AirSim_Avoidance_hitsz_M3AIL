#include "airsim_ros_wrapper.h"

using namespace msr::airlib;
using namespace std;

const std::unordered_map<int, std::string> AirsimROSWrapper::image_type_int_to_string_map_ = {
	{0, "Scene"},
	{1, "DepthPlanner"},
	{2, "DepthPerspective"},
	{3, "DepthVis"},
	{4, "DisparityNormalized"},
	{5, "Segmentation"},
	{6, "SurfaceNormals"},
	{7, "Infrared"}};

AirsimROSWrapper::AirsimROSWrapper(const ros::NodeHandle &nh, const ros::NodeHandle &nh_private, const std::string &host_ip)
	: nh_(nh),
	  nh_private_(nh_private),
	  img_async_spinner_(1, &img_timer_cb_queue_),	   // a thread for image callbacks to be 'spun' by img_async_spinner_
	  lidar_async_spinner_(1, &lidar_timer_cb_queue_), // same as above, but for lidar
	  host_ip_(host_ip),
	  airsim_client_images_(host_ip),
	  airsim_client_lidar_(host_ip)
{
	initialize_airsim();
	initialize_params();
	initialize_vehicles();
	initialize_ros();
}
void AirsimROSWrapper::initialize_params()
{
	// ros params
	nh_private_.getParam("update_airsim_state_every_n_sec", update_airsim_state_every_n_sec_);
	nh_private_.getParam("update_airsim_img_response_every_n_sec", update_airsim_img_response_every_n_sec_);
	nh_private_.getParam("airsim_control_duration", airsim_control_duration_);
	nh_private_.getParam("is_vulkan", is_vulkan_);
	nh_private_.param("world_frame_id", world_frame_id_, world_frame_id_);
	nh_private_.param("odom_frame_id", odom_frame_id_, odom_frame_id_);
	isNED_ = (odom_frame_id_ == AIRSIM_ODOM_FRAME_ID);
}
void AirsimROSWrapper::initialize_ros()
{
	airsim_control_update_timer_ = nh_private_.createTimer(ros::Duration(update_airsim_state_every_n_sec_), &AirsimROSWrapper::drone_state_timer_cb, this);
	if (!airsim_img_request_vehicle_name_pair_vec_.empty())
	{
		ros::TimerOptions timer_options(ros::Duration(update_airsim_img_response_every_n_sec_), boost::bind(&AirsimROSWrapper::img_response_timer_cb, this, _1), &img_timer_cb_queue_);
		airsim_img_response_timer_ = nh_private_.createTimer(timer_options);
		is_used_img_timer_cb_queue_ = true;
	}

	Eigen::Matrix3d nedtoros;
	nedtoros << 1, 0, 0,
		0, -1, 0,
		0, 0, -1; // ros
	Eigen::Quaterniond rosq(nedtoros);
	geometry_msgs::TransformStamped static_transform;
	static_transform.header.stamp = ros::Time::now();
	static_transform.header.frame_id = ROS_FRAME_ID;
	static_transform.child_frame_id = AIRSIM_FRAME_ID;
	static_transform.transform.translation.x = 0;
	static_transform.transform.translation.y = 0;
	static_transform.transform.translation.z = 0;
	static_transform.transform.rotation.x = rosq.x();
	static_transform.transform.rotation.y = rosq.y();
	static_transform.transform.rotation.z = rosq.z();
	static_transform.transform.rotation.w = rosq.w();
	static_tf_pub_.sendTransform(static_transform);

	bool odom_traj_visual_;
	std::string odom_path_topic_;
	nh_private_.getParam("odom_path_topic_", odom_path_topic_);
	nh_private_.getParam("odom_traj_visual_", odom_traj_visual_);
	if(odom_traj_visual_){
		odom_sub_ = nh_private_.subscribe(odom_path_topic_, 1, &AirsimROSWrapper::draw_odom_lines_cb, this);
	}
}
void AirsimROSWrapper::initialize_airsim()
{
	nh_private_.getParam("take_off_height", take_off_height_);
	try
	{
		airsim_client_ = std::unique_ptr<msr::airlib::MultirotorRpcLibClient>(new msr::airlib::MultirotorRpcLibClient(host_ip_));
		airsim_client_->confirmConnection();
		airsim_client_images_.confirmConnection();
		airsim_client_lidar_.confirmConnection();
		airsim_client_->enableApiControl(true);
		airsim_client_->reset();
		airsim_client_->enableApiControl(true);
		airsim_client_->armDisarm(true);
		airsim_client_->takeoffAsync()->waitOnLastTask();
		airsim_client_->moveByVelocityZAsync(0, 0, -take_off_height_, 5, msr::airlib::DrivetrainType::MaxDegreeOfFreedom, msr::airlib::YawMode(false, 0), ""); // move to 3m height
	}
	catch (rpc::rpc_error &e)
	{
		std::string msg = e.get_error().as<std::string>();
		std::cout << "Exception raised by the API, something went wrong." << std::endl
				  << msg << std::endl;
	}
}
void AirsimROSWrapper::initialize_vehicles()
{
	if (!nh_private_.getParam("vehicles/vehicle_name", vehicle_list_) || vehicle_list_.empty())
	{
		ROS_ERROR("vehicles/vehicle_name not found or empty.");
	}
	if (!nh_private_.getParam("all_cameras", camera_list_) || camera_list_.empty())
	{
		ROS_ERROR("all_cameras not found or empty.");
	}
	std::vector<std::string> sensor_list = {"Barometer", "Imu", "Gps", "Magnetometer", "Distance", "Lidar", "Echo", "GPULidar", "SensorTemplate", "MarlocUwb", "Wifi"};
	std::map<std::string, int> sensor_type_map = {
		{"Barometer", 1},
		{"Imu", 2},
		{"Gps", 3},
		{"Magnetometer", 4},
		{"Distance", 5},
		{"Lidar", 6},
		{"Echo", 7},
		{"GPULidar", 8},
		{"SensorTemplate", 9},
		{"MarlocUwb", 10},
		{"Wifi", 11}};

	image_transport::ImageTransport image_transporter(nh_private_);
	std::vector<ImageRequest> current_image_request_vec;
	image_pub_vec_.clear();
	airsim_img_request_vehicle_name_pair_vec_.clear();
	camera_info_msg_vec_.clear();
	cam_info_pub_vec_.clear();
	size_t lidar_cnt = 0;

	vehicle_name_ptr_map_.clear();
	for (const auto &curr_vehicle_name : vehicle_list_)
	{
		std::unique_ptr<MultiRotorROS> vehicle_ros = nullptr;
		vehicle_ros = std::unique_ptr<MultiRotorROS>(new MultiRotorROS());
		vehicle_ros->vehicle_name = curr_vehicle_name;
		vehicle_ros->odom_frame_id = curr_vehicle_name + "_" + odom_frame_id_;
		vehicle_ros->odom_local_pub = nh_private_.advertise<nav_msgs::Odometry>(curr_vehicle_name + "/" + odom_frame_id_, 1);

		vehicle_ros->vel_cmd_body_frame_sub = nh_private_.subscribe<airsim_ros_pkgs::VelCmd>(curr_vehicle_name + "/vel_cmd_body_frame", 1,
																							 boost::bind(&AirsimROSWrapper::vel_cmd_body_frame_cb, this, _1, vehicle_ros->vehicle_name)); // todo ros::TransportHints().tcpNoDelay();
		vehicle_ros->vel_cmd_world_frame_sub = nh_private_.subscribe<airsim_ros_pkgs::VelCmd>(curr_vehicle_name + "/vel_cmd_world_frame", 1,
																							  boost::bind(&AirsimROSWrapper::vel_cmd_world_frame_cb, this, _1, vehicle_ros->vehicle_name));
		vehicle_ros->rpy_cmd_sub = nh_private_.subscribe<mavros_msgs::AttitudeTarget>(curr_vehicle_name + "/setpoint_raw/attitude", 1,
																					  boost::bind(&AirsimROSWrapper::rpy_thrust_cmd_cb, this, _1, vehicle_ros->vehicle_name));

		std::string camera_base = "vehicles/" + curr_vehicle_name + "/camera"; // use to get vehicle parameters
		std::string sensor_base = "vehicles/" + curr_vehicle_name + "/sensor"; // use to get vehicle parameters
		initialize_airsim_pid(curr_vehicle_name);
		ROS_INFO_STREAM("== Drone: " << curr_vehicle_name << " ==");
		// begin to config the cameras
		current_image_request_vec.clear();
		for (const auto &curr_camera_name : camera_list_)
		{
			std::string base = camera_base + "/" + curr_camera_name;
			bool enable = false;
			std::vector<int> image_types;
			float width = 0, height = 0;
			if (!nh_private_.getParam(base + "/enable", enable) || !enable)
			{
				continue;
			}
			nh_private_.getParam(base + "/image_types", image_types);
			nh_private_.getParam(base + "/width", width);
			nh_private_.getParam(base + "/height", height);

			sensor_msgs::CameraInfo cam_info_msg = generate_cam_info(curr_camera_name, curr_vehicle_name, width, height);
			std::string frame_id = curr_vehicle_name + "_" + curr_camera_name;
			cam_info_msg.header.frame_id = frame_id;
			for (auto image_type : image_types)
			{
				ImageType curr_image_type = msr::airlib::Utils::toEnum<ImageType>(image_type);
				// if scene / segmentation / surface normals / infrared, get uncompressed image with pixels_as_floats = false
				if (image_type == 0 || image_type == 5 || image_type == 6 || image_type == 7)
				{
					current_image_request_vec.push_back(ImageRequest(curr_camera_name, curr_image_type, false, false));
				}
				// if {DepthPlanner, DepthPerspective, DepthVis, DisparityNormalized}, get float image
				else
				{
					current_image_request_vec.push_back(ImageRequest(curr_camera_name, curr_image_type, true));
				}
				image_pub_vec_.push_back(image_transporter.advertise(curr_vehicle_name + "/" + curr_camera_name + "/" + image_type_int_to_string_map_.at(image_type), 1));
				camera_info_msg_vec_.push_back(cam_info_msg);
				cam_info_pub_vec_.push_back(nh_private_.advertise<sensor_msgs::CameraInfo>(curr_vehicle_name + "/" + curr_camera_name + "/" + image_type_int_to_string_map_.at(image_type) + "/camera_info", 10));
			}
			std::ostringstream oss;
			oss << "[";
			for (size_t i = 0; i < image_types.size(); ++i)
			{
				oss << image_types[i];
				if (i != image_types.size() - 1)
					oss << ", ";
			}
			oss << "]";
			ROS_INFO_STREAM("Camera: " << curr_camera_name);
			ROS_INFO_STREAM("  Enabled: " << std::boolalpha << enable);
			ROS_INFO_STREAM("  Image type: " << oss.str());
			ROS_INFO_STREAM("  Resolution: W " << width << " x H " << height);
		} // for camera
		airsim_img_request_vehicle_name_pair_vec_.push_back(std::make_pair(current_image_request_vec, curr_vehicle_name));
		// begin to config the sensors
		std::vector<SensorPublisher> sensors_publish_vec;
		for (const auto &curr_sensor_type : sensor_list)
		{
			std::string base = sensor_base + "/" + curr_sensor_type;
			bool enable = false;
			std::string sensor_name;
			SensorType sensor_type = msr::airlib::Utils::toEnum<SensorType>(sensor_type_map.at(curr_sensor_type));
			SensorPublisher sensor_pub;
			if (!nh_private_.getParam(base + "/enable", enable) || !enable)
			{
				continue;
			}
			if (!nh_private_.getParam(base + "/sensor_name", sensor_name))
			{
				continue;
			}
			SensorPublisher sensor_publisher;
			sensor_publisher.sensor_name = sensor_name;
			sensor_publisher.sensor_type = sensor_type;
			switch (sensor_type)
			{
			case SensorBase::SensorType::Barometer:
			{
				// std::cout << "Barometer" << std::endl;
				// sensor_publisher.publisher = nh_private_.advertise<airsim_ros_pkgs::Altimeter>(curr_vehicle_name + "/altimeter/" + sensor_name, 10);
				break;
			}
			case SensorBase::SensorType::Imu:
			{
				sensor_publisher.publisher = nh_private_.advertise<sensor_msgs::Imu>(curr_vehicle_name + "/imu/" + sensor_name, 10);
				break;
			}
			case SensorBase::SensorType::Gps:
			{
				sensor_publisher.publisher = nh_private_.advertise<sensor_msgs::NavSatFix>(curr_vehicle_name + "/gps/" + sensor_name, 10);
				break;
			}
			case SensorBase::SensorType::Magnetometer:
			{
				sensor_publisher.publisher = nh_private_.advertise<sensor_msgs::MagneticField>(curr_vehicle_name + "/magnetometer/" + sensor_name, 10);
				break;
			}
			case SensorBase::SensorType::Distance:
			{
				sensor_publisher.publisher = nh_private_.advertise<sensor_msgs::Range>(curr_vehicle_name + "/distance/" + sensor_name, 10);
				break;
			}
			case SensorBase::SensorType::Lidar:
			{
				// std::cout << "Lidar" << std::endl;
				// auto lidar_setting = *static_cast<LidarSetting*>(sensor_setting.get());
				// set_nans_to_zeros_in_pose(*vehicle_setting, lidar_setting);
				// append_static_lidar_tf(vehicle_ros.get(), sensor_name, lidar_setting);
				// sensor_publisher.publisher = nh_private_.advertise<sensor_msgs::PointCloud2>(curr_vehicle_name + "/lidar/" + sensor_name, 10);
				break;
			}
			default:
			{
				throw std::invalid_argument("Unexpected sensor type");
			}
			}
			sensors_publish_vec.emplace_back(sensor_publisher);
			ROS_INFO_STREAM("Sensor: " << curr_sensor_type);
			ROS_INFO_STREAM("  Enabled: " << std::boolalpha << enable);
			ROS_INFO_STREAM("  Name: " << (sensor_name.empty() ? "(default)" : sensor_name));
		} // for sensor
		auto isLidar = std::function<bool(const SensorPublisher &pub)>([](const SensorPublisher &pub)
																	   { return pub.sensor_type == SensorBase::SensorType::Lidar; });
		size_t cnt = std::count_if(sensors_publish_vec.begin(), sensors_publish_vec.end(), isLidar);
		lidar_cnt += cnt;
		vehicle_ros->lidar_pubs.resize(cnt);
		vehicle_ros->sensor_pubs.resize(sensors_publish_vec.size() - cnt);
		std::partition_copy(sensors_publish_vec.begin(), sensors_publish_vec.end(), vehicle_ros->lidar_pubs.begin(), vehicle_ros->sensor_pubs.begin(), isLidar);
		vehicle_name_ptr_map_.emplace(curr_vehicle_name, std::move(vehicle_ros)); // allows fast lookup in command callbacks in case of a lot of drones
	} // for vehicle
}
void print_pid_gains(const std::vector<float> &pid_gain_p, const std::vector<float> &pid_gain_i, const std::vector<float> &pid_gain_d)
{
	std::cout << "PID Gains (P, I, D):" << std::endl;
	std::cout << "P: ";
	for (const auto &gain : pid_gain_p)
	{
		std::cout << gain << " ";
	}
	std::cout << std::endl;

	std::cout << "I: ";
	for (const auto &gain : pid_gain_i)
	{
		std::cout << gain << " ";
	}
	std::cout << std::endl;

	std::cout << "D: ";
	for (const auto &gain : pid_gain_d)
	{
		std::cout << gain << " ";
	}
	std::cout << std::endl;
}
void AirsimROSWrapper::initialize_airsim_pid(const std::string &vehicle_name_)
{
	std::string vehicle_base = "vehicles/" + vehicle_name_;
	std::vector<std::string> controller_list = {"position_controller", "velocity_controller", "anglelevel_controller", "anglerate_controller"};
	int index = 0;
	for (const auto &controller_name : controller_list)
	{
		index += 1;
		bool enable = false;
		float kpx, kpy, kpz, kix, kiy, kiz, kdx, kdy, kdz;
		std::string pid_base = vehicle_base + "/" + controller_name;
		if (!nh_private_.getParam(pid_base + "/enable", enable) || !enable)
		{
			continue;
		}
		nh_private_.getParam(pid_base + "/kpx", kpx);
		nh_private_.getParam(pid_base + "/kpy", kpy);
		nh_private_.getParam(pid_base + "/kpz", kpz);

		nh_private_.getParam(pid_base + "/kix", kix);
		nh_private_.getParam(pid_base + "/kiy", kiy);
		nh_private_.getParam(pid_base + "/kiz", kiz);

		nh_private_.getParam(pid_base + "/kdx", kdx);
		nh_private_.getParam(pid_base + "/kdy", kdy);
		nh_private_.getParam(pid_base + "/kdz", kdz);
		msr::airlib::vector<float> pid_gain_p = {kpx, kpy, kpz};
		msr::airlib::vector<float> pid_gain_i = {kix, kiy, kiz};
		msr::airlib::vector<float> pid_gain_d = {kdx, kdy, kdz};
		switch (index)
		{
		case 1:
			airsim_client_->setPositionControllerGains(pid_gain_p, pid_gain_i, pid_gain_d, vehicle_name_);
			std::cout << "Position controller PID gains set for vehicle " << vehicle_name_ << std::endl;
			print_pid_gains(pid_gain_p, pid_gain_i, pid_gain_d);
			break;
		case 2:
			airsim_client_->setVelocityControllerGains(pid_gain_p, pid_gain_i, pid_gain_d, vehicle_name_);
			std::cout << "Velocity controller PID gains set for vehicle " << vehicle_name_ << std::endl;
			print_pid_gains(pid_gain_p, pid_gain_i, pid_gain_d);
			break;
		case 3:
			airsim_client_->setAngleLevelControllerGains(pid_gain_p, pid_gain_i, pid_gain_d, vehicle_name_);
			std::cout << "Angle level controller PID gains set for vehicle " << vehicle_name_ << std::endl;
			print_pid_gains(pid_gain_p, pid_gain_i, pid_gain_d);
			break;
		case 4:
			airsim_client_->setAngleRateControllerGains(pid_gain_p, pid_gain_i, pid_gain_d, vehicle_name_);
			std::cout << "Angle rate controller PID gains set for vehicle " << vehicle_name_ << std::endl;
			print_pid_gains(pid_gain_p, pid_gain_i, pid_gain_d);
			break;
		default:
			break;
		}
	}
}
// data wrapper
tf2::Quaternion AirsimROSWrapper::get_tf2_quat(const msr::airlib::Quaternionr &airlib_quat) const
{
	return tf2::Quaternion(airlib_quat.x(), airlib_quat.y(), airlib_quat.z(), airlib_quat.w());
}
msr::airlib::Quaternionr AirsimROSWrapper::get_airlib_quat(const geometry_msgs::Quaternion &geometry_msgs_quat) const
{
	return msr::airlib::Quaternionr(geometry_msgs_quat.w, geometry_msgs_quat.x, geometry_msgs_quat.y, geometry_msgs_quat.z);
}
msr::airlib::Quaternionr AirsimROSWrapper::get_airlib_quat(const tf2::Quaternion &tf2_quat) const
{
	return msr::airlib::Quaternionr(tf2_quat.w(), tf2_quat.x(), tf2_quat.y(), tf2_quat.z());
}
msr::airlib::Pose AirsimROSWrapper::get_airlib_pose(const float &x, const float &y, const float &z, const msr::airlib::Quaternionr &airlib_quat) const
{
	return msr::airlib::Pose(msr::airlib::Vector3r(x, y, z), airlib_quat);
}
nav_msgs::Odometry AirsimROSWrapper::get_odom_msg_from_multirotor_state(const msr::airlib::MultirotorState &drone_state) const
{
	nav_msgs::Odometry odom_msg;
	odom_msg.pose.pose.position.x = drone_state.getPosition().x();
	odom_msg.pose.pose.position.y = drone_state.getPosition().y();
	odom_msg.pose.pose.position.z = drone_state.getPosition().z();
	odom_msg.pose.pose.orientation.x = drone_state.getOrientation().x();
	odom_msg.pose.pose.orientation.y = drone_state.getOrientation().y();
	odom_msg.pose.pose.orientation.z = drone_state.getOrientation().z();
	odom_msg.pose.pose.orientation.w = drone_state.getOrientation().w();
	odom_msg.twist.twist.linear.x = drone_state.kinematics_estimated.twist.linear.x();
	odom_msg.twist.twist.linear.y = drone_state.kinematics_estimated.twist.linear.y();
	odom_msg.twist.twist.linear.z = drone_state.kinematics_estimated.twist.linear.z();
	odom_msg.twist.twist.angular.x = drone_state.kinematics_estimated.twist.angular.x();
	odom_msg.twist.twist.angular.y = drone_state.kinematics_estimated.twist.angular.y();
	odom_msg.twist.twist.angular.z = drone_state.kinematics_estimated.twist.angular.z();
	return odom_msg;
}
nav_msgs::Odometry AirsimROSWrapper::get_odom_msg_from_truth_state(const msr::airlib::Kinematics::State &truth_state) const
{
	nav_msgs::Odometry odom_msg;
	odom_msg.pose.pose.position.x = truth_state.pose.position.x();
	odom_msg.pose.pose.position.y = truth_state.pose.position.y();
	odom_msg.pose.pose.position.z = truth_state.pose.position.z();
	odom_msg.pose.pose.orientation.x = truth_state.pose.orientation.x();
	odom_msg.pose.pose.orientation.y = truth_state.pose.orientation.y();
	odom_msg.pose.pose.orientation.z = truth_state.pose.orientation.z();
	odom_msg.pose.pose.orientation.w = truth_state.pose.orientation.w();
	odom_msg.twist.twist.linear.x = truth_state.twist.linear.x();
	odom_msg.twist.twist.linear.y = truth_state.twist.linear.y();
	odom_msg.twist.twist.linear.z = truth_state.twist.linear.z();
	odom_msg.twist.twist.angular.x = truth_state.twist.angular.x();
	odom_msg.twist.twist.angular.y = truth_state.twist.angular.y();
	odom_msg.twist.twist.angular.z = truth_state.twist.angular.z();
	if (!isNED_)
	{
		odom_msg.pose.pose.position.y = -odom_msg.pose.pose.position.y;
		odom_msg.pose.pose.position.z = -odom_msg.pose.pose.position.z;
		odom_msg.twist.twist.linear.y = -odom_msg.twist.twist.linear.y;
		odom_msg.twist.twist.linear.z = -odom_msg.twist.twist.linear.z;
		odom_msg.twist.twist.angular.y = -odom_msg.twist.twist.angular.y;
		odom_msg.twist.twist.angular.z = -odom_msg.twist.twist.angular.z;
		Eigen::Quaterniond attitude_quater;
		attitude_quater.w() = odom_msg.pose.pose.orientation.w;
		attitude_quater.x() = odom_msg.pose.pose.orientation.x;
		attitude_quater.y() = odom_msg.pose.pose.orientation.y;
		attitude_quater.z() = odom_msg.pose.pose.orientation.z; // NED
		Eigen::Matrix3d rota = attitude_quater.toRotationMatrix();
		Eigen::Matrix3d nedtoros;
		nedtoros << 1, 0, 0,
			0, -1, 0,
			0, 0, -1; // nedtoros
		rota = nedtoros * rota * nedtoros.transpose();
		Eigen::Quaterniond rosq(rota);
		odom_msg.pose.pose.orientation.w = rosq.w();
		odom_msg.pose.pose.orientation.x = rosq.x();
		odom_msg.pose.pose.orientation.y = rosq.y();
		odom_msg.pose.pose.orientation.z = rosq.z();
	}
	return odom_msg;
}
sensor_msgs::ImagePtr AirsimROSWrapper::get_img_msg_from_response(const ImageResponse &img_response,
																  const ros::Time curr_ros_time,
																  const std::string frame_id)
{
	sensor_msgs::ImagePtr img_msg_ptr = boost::make_shared<sensor_msgs::Image>();
	img_msg_ptr->data = img_response.image_data_uint8;
	img_msg_ptr->step = img_response.width * 3; // todo un-hardcode. image_width*num_bytes
	img_msg_ptr->header.stamp = curr_ros_time;
	// img_msg_ptr->header.stamp = airsim_timestamp_to_ros(img_response.time_stamp);
	img_msg_ptr->header.frame_id = frame_id;
	img_msg_ptr->height = img_response.height;
	img_msg_ptr->width = img_response.width;
	img_msg_ptr->encoding = "bgr8";
	if (is_vulkan_)
		img_msg_ptr->encoding = "rgb8";
	img_msg_ptr->is_bigendian = 0;
	return img_msg_ptr;
}
sensor_msgs::ImagePtr AirsimROSWrapper::get_depth_img_msg_from_response(const ImageResponse &img_response,
																		const ros::Time curr_ros_time,
																		const std::string frame_id)
{
	// todo using img_response.image_data_float direclty as done get_img_msg_from_response() throws an error,
	// hence the dependency on opencv and cv_bridge. however, this is an extremely fast op, so no big deal.
	cv::Mat depth_img = manual_decode_depth(img_response);
	sensor_msgs::ImagePtr depth_img_msg = cv_bridge::CvImage(std_msgs::Header(), "32FC1", depth_img).toImageMsg();
	depth_img_msg->header.stamp = curr_ros_time;
	// depth_img_msg->header.stamp = airsim_timestamp_to_ros(img_response.time_stamp);
	depth_img_msg->header.frame_id = frame_id;
	return depth_img_msg;
}
sensor_msgs::MagneticField AirsimROSWrapper::get_mag_msg_from_airsim(const msr::airlib::MagnetometerBase::Output &mag_data) const
{
	sensor_msgs::MagneticField mag_msg;
	mag_msg.magnetic_field.x = mag_data.magnetic_field_body.x();
	mag_msg.magnetic_field.y = mag_data.magnetic_field_body.y();
	mag_msg.magnetic_field.z = mag_data.magnetic_field_body.z();
	std::copy(std::begin(mag_data.magnetic_field_covariance),
			  std::end(mag_data.magnetic_field_covariance),
			  std::begin(mag_msg.magnetic_field_covariance));
	mag_msg.header.stamp = ros::Time::now();
	// mag_msg.header.stamp = airsim_timestamp_to_ros(mag_data.time_stamp);

	return mag_msg;
}
// todo covariances
sensor_msgs::NavSatFix AirsimROSWrapper::get_gps_msg_from_airsim(const msr::airlib::GpsBase::Output &gps_data) const
{
	sensor_msgs::NavSatFix gps_msg;
	gps_msg.header.stamp = ros::Time::now();
	// gps_msg.header.stamp = airsim_timestamp_to_ros(gps_data.time_stamp);
	gps_msg.latitude = gps_data.gnss.geo_point.latitude;
	gps_msg.longitude = gps_data.gnss.geo_point.longitude;
	gps_msg.altitude = gps_data.gnss.geo_point.altitude;
	gps_msg.status.service = sensor_msgs::NavSatStatus::SERVICE_GLONASS;
	gps_msg.status.status = gps_data.gnss.fix_type;

	return gps_msg;
}
sensor_msgs::Imu AirsimROSWrapper::get_imu_msg_from_airsim(const msr::airlib::ImuBase::Output &imu_data) const
{
	sensor_msgs::Imu imu_msg;
	imu_msg.header.stamp = ros::Time::now();
	// imu_msg.header.stamp = airsim_timestamp_to_ros(imu_data.time_stamp);
	imu_msg.orientation.x = imu_data.orientation.x();
	imu_msg.orientation.y = imu_data.orientation.y();
	imu_msg.orientation.z = imu_data.orientation.z();
	imu_msg.orientation.w = imu_data.orientation.w();

	// todo radians per second
	imu_msg.angular_velocity.x = imu_data.angular_velocity.x();
	imu_msg.angular_velocity.y = imu_data.angular_velocity.y();
	imu_msg.angular_velocity.z = imu_data.angular_velocity.z();

	// meters/s2^m
	imu_msg.linear_acceleration.x = imu_data.linear_acceleration.x();
	imu_msg.linear_acceleration.y = imu_data.linear_acceleration.y();
	imu_msg.linear_acceleration.z = imu_data.linear_acceleration.z();

	// imu_msg.orientation_covariance = ;
	// imu_msg.angular_velocity_covariance = ;
	// imu_msg.linear_acceleration_covariance = ;
	return imu_msg;
}
sensor_msgs::Range AirsimROSWrapper::get_range_from_airsim(const msr::airlib::DistanceSensorData &dist_data) const
{
	sensor_msgs::Range dist_msg;
	dist_msg.header.stamp = ros::Time::now();
	// dist_msg.header.stamp = airsim_timestamp_to_ros(dist_data.time_stamp);
	dist_msg.range = dist_data.distance;
	dist_msg.min_range = dist_data.min_distance;
	dist_msg.max_range = dist_data.min_distance;

	return dist_msg;
}
// callback
void AirsimROSWrapper::drone_state_timer_cb(const ros::TimerEvent &event)
{
	process_and_publish_vehicle_state();
}
void AirsimROSWrapper::img_response_timer_cb(const ros::TimerEvent &event)
{
	try
	{
		int image_response_idx = 0;
		for (const auto &airsim_img_request_vehicle_name_pair : airsim_img_request_vehicle_name_pair_vec_)
		{
			const std::vector<ImageResponse> &img_response = airsim_client_images_.simGetImages(airsim_img_request_vehicle_name_pair.first, airsim_img_request_vehicle_name_pair.second);

			if (img_response.size() == airsim_img_request_vehicle_name_pair.first.size())
			{
				process_and_publish_img_response(img_response, image_response_idx, airsim_img_request_vehicle_name_pair.second);
				image_response_idx += img_response.size();
			}
		}
	}
	catch (rpc::rpc_error &e)
	{
		std::string msg = e.get_error().as<std::string>();
		std::cout << "Exception raised by the API, didn't get image response." << std::endl
				  << msg << std::endl;
	}
}
void AirsimROSWrapper::rpy_thrust_cmd_cb(const mavros_msgs::AttitudeTarget::ConstPtr &attitude_cmd_msg, const string &vehicle_name_)
{
	static bool is_first_cmd = true;

	if (isNED_)
	{
		if (attitude_cmd_msg->type_mask & mavros_msgs::AttitudeTarget::IGNORE_ATTITUDE)
		{
			if (is_first_cmd)
			{
				is_first_cmd = false;
				std::cout << "is NED, using bodyrate control." << std::endl;
			}
			static_cast<msr::airlib::MultirotorRpcLibClient *>(airsim_client_.get())->moveByAngleRatesThrottleAsync(attitude_cmd_msg->body_rate.x, attitude_cmd_msg->body_rate.y, attitude_cmd_msg->body_rate.z, attitude_cmd_msg->thrust, airsim_control_duration_, vehicle_name_);
		}
		else if ((attitude_cmd_msg->type_mask & mavros_msgs::AttitudeTarget::IGNORE_PITCH_RATE) || (attitude_cmd_msg->type_mask & mavros_msgs::AttitudeTarget::IGNORE_ROLL_RATE) || (attitude_cmd_msg->type_mask & mavros_msgs::AttitudeTarget::IGNORE_YAW_RATE))
		{
			if (is_first_cmd)
			{
				is_first_cmd = false;
				std::cout << "is NED, using attitude control." << std::endl;
			}
			float pitch, roll, yaw;
			Eigen::Quaternionf q;
			q.w() = attitude_cmd_msg->orientation.w;
			q.x() = attitude_cmd_msg->orientation.x;
			q.y() = attitude_cmd_msg->orientation.y;
			q.z() = attitude_cmd_msg->orientation.z;
			VectorMath::toEulerianAngle(q, pitch, roll, yaw);
			static_cast<msr::airlib::MultirotorRpcLibClient *>(airsim_client_.get())->moveByRollPitchYawThrottleAsync(roll, pitch, yaw, attitude_cmd_msg->thrust, airsim_control_duration_, vehicle_name_);
		}
	}
	else
	{
		if (attitude_cmd_msg->type_mask & mavros_msgs::AttitudeTarget::IGNORE_ATTITUDE)
		{
			if (is_first_cmd)
			{
				is_first_cmd = false;
				std::cout << "not NED, using bodyrate control." << std::endl;
			}
			static_cast<msr::airlib::MultirotorRpcLibClient *>(airsim_client_.get())->moveByAngleRatesThrottleAsync(attitude_cmd_msg->body_rate.x, -attitude_cmd_msg->body_rate.y, -attitude_cmd_msg->body_rate.z, attitude_cmd_msg->thrust, airsim_control_duration_, vehicle_name_);
		}
		else if ((attitude_cmd_msg->type_mask & mavros_msgs::AttitudeTarget::IGNORE_PITCH_RATE) || (attitude_cmd_msg->type_mask & mavros_msgs::AttitudeTarget::IGNORE_ROLL_RATE) || (attitude_cmd_msg->type_mask & mavros_msgs::AttitudeTarget::IGNORE_YAW_RATE))
		{
			if (is_first_cmd)
			{
				is_first_cmd = false;
				std::cout << "not NED, using attitude control." << std::endl;
			}
			float pitch, roll, yaw;
			Eigen::Quaternionf q;
			q.w() = attitude_cmd_msg->orientation.w;
			q.x() = attitude_cmd_msg->orientation.x;
			q.y() = attitude_cmd_msg->orientation.y;
			q.z() = attitude_cmd_msg->orientation.z;
			Eigen::Matrix3f rota = q.toRotationMatrix();
			Eigen::Matrix3f rostoned;
			rostoned << 1, 0, 0,
				0, -1, 0,
				0, 0, -1; // nedtoros
			rota = rostoned * rota * rostoned.transpose();
			Eigen::Quaternionf nedq(rota);
			VectorMath::toEulerianAngle(nedq, pitch, roll, yaw);
			static_cast<msr::airlib::MultirotorRpcLibClient *>(airsim_client_.get())->moveByRollPitchYawThrottleAsync(roll, pitch, yaw, attitude_cmd_msg->thrust, airsim_control_duration_, vehicle_name_);
		}
	}
}
void AirsimROSWrapper::process_and_publish_img_response(const std::vector<ImageResponse> &img_response_vec, const int img_response_idx, const std::string &vehicle_name)
{
	ros::Time curr_ros_time = ros::Time::now();
	int img_response_idx_internal = img_response_idx;
	std::unordered_map<std::string, int> camera_tf_published_list;
	for (auto camera_name : camera_list_)
	{
		camera_tf_published_list.insert({camera_name, 0});
	}
	for (const auto &curr_img_response : img_response_vec)
	{
		std::string frame_id = vehicle_name + "_" + curr_img_response.camera_name;
		ros::Time curr_airsim_time = airsim_timestamp_to_ros(curr_img_response.time_stamp);
		if (camera_tf_published_list[curr_img_response.camera_name] == 0)
		{
			publish_camera_tf(curr_img_response, curr_ros_time, AIRSIM_FRAME_ID, frame_id);
			camera_tf_published_list[curr_img_response.camera_name] = 1;
		}
		// DepthPlanner / DepthPerspective / DepthVis / DisparityNormalized
		if (curr_img_response.pixels_as_float)
		{
			image_pub_vec_[img_response_idx_internal].publish(get_depth_img_msg_from_response(curr_img_response,
																							  curr_ros_time,
																							  frame_id));
		}
		// Scene / Segmentation / SurfaceNormals / Infrared
		else
		{
			image_pub_vec_[img_response_idx_internal].publish(get_img_msg_from_response(curr_img_response,
																						curr_ros_time,
																						frame_id));
		}
		camera_info_msg_vec_[img_response_idx_internal].header.stamp = curr_ros_time;
		cam_info_pub_vec_[img_response_idx_internal].publish(camera_info_msg_vec_[img_response_idx_internal]);
		img_response_idx_internal++;
	}
}
void AirsimROSWrapper::process_and_publish_vehicle_state()
{
	for (auto &vehicle_name_ptr_pair : vehicle_name_ptr_map_)
	{
		auto &vehicle_name = vehicle_name_ptr_pair.first;
		auto &vehicle_ros = vehicle_name_ptr_pair.second;
		std::string frame_id = vehicle_ros->odom_frame_id;
		vehicle_ros->stamp = ros::Time::now();
		// odom
		vehicle_ros->curr_drone_state = airsim_client_->getMultirotorState(vehicle_ros->vehicle_name);
		vehicle_ros->truth_state = airsim_client_->simGetGroundTruthKinematics(vehicle_ros->vehicle_name);
		vehicle_ros->curr_odom = get_odom_msg_from_truth_state(vehicle_ros->truth_state);
		vehicle_ros->curr_odom.header.stamp = ros::Time::now();
		vehicle_ros->curr_odom.header.frame_id = isNED_ ? AIRSIM_FRAME_ID : ROS_FRAME_ID;
		vehicle_ros->curr_odom.child_frame_id = frame_id;
		vehicle_ros->odom_local_pub.publish(vehicle_ros->curr_odom);
		// sensors
		for (auto &sensor_publisher : vehicle_ros->sensor_pubs)
		{
			switch (sensor_publisher.sensor_type)
			{
			case SensorBase::SensorType::Barometer:
			{
				// auto baro_data = airsim_client_->getBarometerData(sensor_publisher.sensor_name, vehicle_ros->vehicle_name);
				// airsim_ros_pkgs::Altimeter alt_msg = get_altimeter_msg_from_airsim(baro_data);
				// alt_msg.header.frame_id = vehicle_ros->vehicle_name;
				// sensor_publisher.publisher.publish(alt_msg);
				break;
			}
			case SensorBase::SensorType::Imu:
			{
				auto imu_data = airsim_client_->getImuData(sensor_publisher.sensor_name, vehicle_ros->vehicle_name);
				sensor_msgs::Imu imu_msg = get_imu_msg_from_airsim(imu_data);
				imu_msg.header.frame_id = vehicle_ros->odom_frame_id;
				sensor_publisher.publisher.publish(imu_msg);
				break;
			}
			case SensorBase::SensorType::Distance:
			{
				auto distance_data = airsim_client_->getDistanceSensorData(sensor_publisher.sensor_name, vehicle_ros->vehicle_name);
				sensor_msgs::Range dist_msg = get_range_from_airsim(distance_data);
				dist_msg.header.frame_id = vehicle_ros->odom_frame_id;
				sensor_publisher.publisher.publish(dist_msg);
				break;
			}
			case SensorBase::SensorType::Gps:
			{
				auto gps_data = airsim_client_->getGpsData(sensor_publisher.sensor_name, vehicle_ros->vehicle_name);
				sensor_msgs::NavSatFix gps_msg = get_gps_msg_from_airsim(gps_data);
				gps_msg.header.frame_id = vehicle_ros->odom_frame_id;
				sensor_publisher.publisher.publish(gps_msg);
				break;
			}
			case SensorBase::SensorType::Lidar:
			{
				// handled via callback
				break;
			}
			case SensorBase::SensorType::Magnetometer:
			{
				auto mag_data = airsim_client_->getMagnetometerData(sensor_publisher.sensor_name, vehicle_ros->vehicle_name);
				sensor_msgs::MagneticField mag_msg = get_mag_msg_from_airsim(mag_data);
				mag_msg.header.frame_id = vehicle_ros->odom_frame_id;
				sensor_publisher.publisher.publish(mag_msg);
				break;
			}
			}
		} // for sensors
	}
}
cv::Mat AirsimROSWrapper::manual_decode_depth(const ImageResponse &img_response) const
{
	cv::Mat mat(img_response.height, img_response.width, CV_32FC1, cv::Scalar(0));
	int img_width = img_response.width;

	for (int row = 0; row < img_response.height; row++)
		for (int col = 0; col < img_width; col++)
			mat.at<float>(row, col) = img_response.image_data_float[row * img_width + col];
	return mat;
}
ros::Time AirsimROSWrapper::chrono_timestamp_to_ros(const std::chrono::system_clock::time_point &stamp) const
{
	auto dur = std::chrono::duration<double>(stamp.time_since_epoch());
	ros::Time cur_time;
	cur_time.fromSec(dur.count());
	return cur_time;
}
ros::Time AirsimROSWrapper::airsim_timestamp_to_ros(const msr::airlib::TTimePoint &stamp) const
{
	// airsim appears to use chrono::system_clock with nanosecond precision
	std::chrono::nanoseconds dur(stamp);
	std::chrono::time_point<std::chrono::system_clock> tp(dur);
	ros::Time cur_time = chrono_timestamp_to_ros(tp);
	return cur_time;
}

sensor_msgs::CameraInfo AirsimROSWrapper::generate_cam_info(const std::string &camera_name,
															const std::string &vehicle_name, float width, float height) const
{
	sensor_msgs::CameraInfo cam_info_msg;
	msr::airlib::CameraInfo airsim_cam_info = airsim_client_->simGetCameraInfo(camera_name, vehicle_name);
	double hfov = DEG2RAD(airsim_cam_info.fov);
	double vfov = hfov2vfov(hfov, height, width);
	std::cout << "hfov: " << RAD2DEG(hfov) << " vfov: " << RAD2DEG(vfov) << std::endl;
	double fx = (width * 0.5) / std::tan(hfov * 0.5);
	double fy = (height * 0.5) / std::tan(vfov * 0.5); // fx is equal to fy (this is for learning based, hiahia~)
	double cx = width * 0.5;
	double cy = height * 0.5;
	cam_info_msg.K = {fx, 0, cx,
					  0, fy, cy,
					  0, 0, 1};
	cam_info_msg.P = {fx, 0, cx, 0,
					  0, fy, cy, 0,
					  0, 0, 1, 0};
	cam_info_msg.width = static_cast<uint32_t>(width);
	cam_info_msg.height = static_cast<uint32_t>(height);
	return cam_info_msg;
}
// tf transform
void AirsimROSWrapper::update_and_publish_static_transforms(VehicleROS *vehicle_ros)
{
	if (vehicle_ros && !vehicle_ros->static_tf_msg_vec.empty())
	{
		for (auto &static_tf_msg : vehicle_ros->static_tf_msg_vec)
		{
			static_tf_msg.header.stamp = vehicle_ros->stamp;
			static_tf_pub_.sendTransform(static_tf_msg);
		}
	}
}
void AirsimROSWrapper::publish_camera_tf(const ImageResponse &img_response, const ros::Time &ros_time, const std::string &frame_id, const std::string &child_frame_id)
{
	geometry_msgs::TransformStamped cam_tf_body_msg;
	cam_tf_body_msg.header.stamp = ros_time;
	cam_tf_body_msg.header.frame_id = frame_id;
	cam_tf_body_msg.child_frame_id = child_frame_id;
	cam_tf_body_msg.transform.translation.x = img_response.camera_position.x();
	cam_tf_body_msg.transform.translation.y = img_response.camera_position.y();
	cam_tf_body_msg.transform.translation.z = img_response.camera_position.z();
	cam_tf_body_msg.transform.rotation.x = img_response.camera_orientation.x();
	cam_tf_body_msg.transform.rotation.y = img_response.camera_orientation.y();
	cam_tf_body_msg.transform.rotation.z = img_response.camera_orientation.z();
	cam_tf_body_msg.transform.rotation.w = img_response.camera_orientation.w();
	tf_broadcaster_.sendTransform(cam_tf_body_msg);
}
void AirsimROSWrapper::vel_cmd_body_frame_cb(const airsim_ros_pkgs::VelCmd::ConstPtr &msg, const std::string &vehicle_name)
{
}
void AirsimROSWrapper::vel_cmd_world_frame_cb(const airsim_ros_pkgs::VelCmd::ConstPtr &msg, const std::string &vehicle_name)
{
}
void AirsimROSWrapper::draw_odom_lines_cb(const nav_msgs::Path::ConstPtr &odom_msg)
{
	if (odom_msg->poses.empty())
		return;

	std::vector<msr::airlib::Vector3r> line_points;
	line_points.reserve(odom_msg->poses.size());

	// 遍历 Path 里的点
	for (const auto &pose_stamped : odom_msg->poses)
	{
		const auto &pos = pose_stamped.pose.position;
		line_points.emplace_back(pos.x, -pos.y, -pos.z);
	}
	airsim_client_->simFlushPersistentMarkers(); // 清除之前的线条
	// 设置颜色（蓝色）
	const msr::airlib::vector<float> color{1.0f, 0.0f, 0.0f};

	// 调用 AirSim API 画线
	airsim_client_->simPlotLineStrip(
		line_points, // 点集
		color,		 // 颜色
		10.0f,		 // 持续时间（秒）
		0.05f,		 // 线宽
		true		 // 持久绘制
	);
}
void AirsimROSWrapper::draw_traj_lines_cb(const visualization_msgs::MarkerArray::ConstPtr &msg)
{
	if (msg->markers.empty())
		return;

	// 假设你只关心第一个 marker，或取 LINE_STRIP 类型的
	const auto &marker = msg->markers[0];

	// 把 ROS 点转换成 AirSim 格式
	std::vector<msr::airlib::Vector3r> line_points;
	line_points.reserve(marker.points.size());
	for (const auto &p : marker.points)
	{
		line_points.emplace_back(p.x, p.y, p.z);
	}

	// 颜色（绿色）
	const msr::airlib::vector<float> color{0.0f, 1.0f, 0.0f};

	// 调用 AirSim API 画线
	// 用固定的 line name "traj_line"，每次调用会覆盖之前的轨迹
	airsim_client_->simPlotLineStrip(
		line_points, // 点集
		color,		 // 颜色
		10.0f,		 // 持续时间（秒）
		0.05f,		 // 线宽
		true		 // 持久绘制
	);
}