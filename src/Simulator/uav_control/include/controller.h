#ifndef __CONTROLLER_H
#define __CONTROLLER_H

#include "control_params.h"
#include "control_input.h"
#include "queue"

struct Desired_State_t
{
    Eigen::Vector3d p;
    Eigen::Vector3d v;
    Eigen::Vector3d a;
    double yaw;
    double head_rate;
    Eigen::Quaterniond q;
    Eigen::Vector3d jerk;
};

struct Controller_Output_t
{
    static constexpr double CTRL_YAW_RATE = 1.0;
    static constexpr double CTRL_YAW = 0.0;

    double roll;
    double pitch;
    double yaw;
    double thrust;
    double roll_rate;
    double pitch_rate;
    double yaw_rate;
    double yaw_mode; // if yaw_mode > 0, CTRL_YAW;
                     // if yaw_mode < 0, CTRL_YAW_RATE
    Eigen::Quaterniond orientation;
    double normalized_thrust;

    Eigen::Vector3d des_v_real;
};

class Controller
{
public:
    Parameter_t &param;
    ros::Publisher ctrl_FCU_pub;

    Eigen::Matrix3d Kp;
    Eigen::Matrix3d Kv;
    Eigen::Matrix3d Ka;
    Eigen::Matrix3d Kvi;
    double Kyaw;
    Eigen::Vector3d int_e_v;

    Controller(Parameter_t &);
    void bodyrate_control_update(const Desired_State_t &des, const Odom_Data_t &odom, Controller_Output_t &u);
    void attitude_control_update(const Desired_State_t &des, const Odom_Data_t &odom, Controller_Output_t &u);
    Controller_Output_t computeNominalReferenceInputs(const Desired_State_t &reference_state,
                                                      const Odom_Data_t &attitude_estimate) const;
    Eigen::Quaterniond computeDesiredAttitude(const Eigen::Vector3d &desired_acceleration,
                                              const double reference_heading,
                                              const Eigen::Quaterniond &attitude_estimate) const;
    Eigen::Vector3d computeRobustBodyXAxis(const Eigen::Vector3d &x_B_prototype,
                                           const Eigen::Vector3d &x_C,
                                           const Eigen::Vector3d &y_C,
                                           const Eigen::Quaterniond &attitude_estimate) const;
    Eigen::Vector3d computeFeedBackControlBodyrates(const Eigen::Quaterniond &desired_attitude,
                                                    const Eigen::Quaterniond &attitude_estimate);
    bool almostZero(const double value) const { return fabs(value) < 0.001; }
    void publish_ctrl(const Controller_Output_t &u, const ros::Time &stamp);
    void config_gain(const Parameter_t::Gain &gain)
    {
        Kp.setZero();
        Kv.setZero();
        Ka.setZero();
        Kvi.setZero();
        Kp(0, 0) = gain.Kp0;
        Kp(1, 1) = gain.Kp1;
        Kp(2, 2) = gain.Kp2;
        Kv(0, 0) = gain.Kv0;
        Kv(1, 1) = gain.Kv1;
        Kv(2, 2) = gain.Kv2;
        Kvi(0, 0) = gain.Kvi0;
        Kvi(1, 1) = gain.Kvi1;
        Kvi(2, 2) = gain.Kvi2;
        Ka(0, 0) = gain.Ka0;
        Ka(1, 1) = gain.Ka1;
        Ka(2, 2) = gain.Ka2;
        Kyaw = gain.Kyaw;
    }
};
#endif