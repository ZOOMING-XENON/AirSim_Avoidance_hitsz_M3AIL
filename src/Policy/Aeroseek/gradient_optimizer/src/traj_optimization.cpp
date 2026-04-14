#include "gradient_optimizer/traj_optimization.h"

void TrajOptimization::loadParam(YAML::Node &cfg)
{
    config_ = cfg;
    ply_resolution = cfg["ply_resolution"].as<double>();
}
void TrajOptimization::getCostAndGradient_v1(ConstRef<Vector<>> traj_coeff, float traj_time, int map_id, Ref<Vector<>> grad, float& cost)
{
    GradientOptimizer grad_traj_opt(config_);
    grad_traj_opt.setSignedDistanceField(esdf_maps_[map_id], ply_resolution);
    grad_traj_opt.setBoundary(map_boundary_min_[map_id], map_boundary_max_[map_id]);

    double cost_;
    std::vector<double> grad_w_;
    grad_traj_opt.getCostAndGradient_v1(traj_coeff, traj_time, cost_, grad_w_); // calcu in world frame

    for (size_t i = 0; i < grad_w_.size(); i++)
    {
        grad(i) = static_cast<float>(grad_w_[i]);
    }
    cost = static_cast<float>(cost_);
}
void TrajOptimization::getCostAndGradient_v2(ConstRef<Vector<>> traj_coeff, ConstRef<Vector<>> traj_time, int map_id, Ref<Vector<>> grad, float& cost)
{
    GradientOptimizer grad_traj_opt(config_);
    grad_traj_opt.setSignedDistanceField(esdf_maps_[map_id], ply_resolution);
    grad_traj_opt.setBoundary(map_boundary_min_[map_id], map_boundary_max_[map_id]);
    double cost_;
    std::vector<double> grad_w_;
    grad_traj_opt.getCostAndGradient_v2(traj_coeff, traj_time, cost_, grad_w_); // calcu in world frame

    for (size_t i = 0; i < grad_w_.size(); i++)
    {
        grad(i) = static_cast<float>(grad_w_[i]);
    }
    cost = static_cast<float>(cost_);
}
