#include "control_node.h"

void mySigintHandler(int sig)
{
    ROS_INFO("[Controller] exit...");
    ros::shutdown();
}

int main(int argc, char *argv[])
{
    signal(SIGINT, mySigintHandler);
    ros::init(argc, argv, "controller_node");
    ros::NodeHandle nh("~");
    Parameter_t param;
    param.config_from_ros_handle(nh);
    param.init();
    Controller controller(param);
    CtrlFSM fsm(param, controller);

    ros::Subscriber odom_sub = nh.subscribe<nav_msgs::Odometry>("odom",
                                                                100,
                                                                boost::bind(&Odom_Data_t::feed, &fsm.odom_data, _1),
                                                                ros::VoidConstPtr(),
                                                                ros::TransportHints().tcpNoDelay());

    ros::Subscriber cmd_sub = nh.subscribe<quadrotor_msgs::PositionCommand>("cmd",
                                                                            100,
                                                                            boost::bind(&Command_Data_t::feed, &fsm.cmd_data, _1),
                                                                            ros::VoidConstPtr(),
                                                                            ros::TransportHints().tcpNoDelay());

    ros::Subscriber imu_sub = nh.subscribe<sensor_msgs::Imu>("imu",
                                                             100,
                                                             boost::bind(&Imu_Data_t::feed, &fsm.imu_data, _1),
                                                             ros::VoidConstPtr(),
                                                             ros::TransportHints().tcpNoDelay());

    fsm.traj_start_trigger_pub = nh.advertise<geometry_msgs::PoseStamped>("/traj_start_trigger", 10);
    fsm.controller.ctrl_FCU_pub = nh.advertise<mavros_msgs::AttitudeTarget>("attitude_control", 10);
    std::cout << "Waiting for FSM init." << std::endl;
    ros::Rate r1(10);
    while (ros::ok() && !fsm.is_init())
    {
        ros::spinOnce();
        r1.sleep();
    }
    std::cout << std::endl;
    // ---- process ---- //
    ROS_INFO("Controller is ready.");
    ros::Rate r2(param.ctrl_rate);
    while (ros::ok())
    {
        r2.sleep();
        ros::spinOnce();
        if (fsm.is_init())
            fsm.process();
    }
    return 0;
}