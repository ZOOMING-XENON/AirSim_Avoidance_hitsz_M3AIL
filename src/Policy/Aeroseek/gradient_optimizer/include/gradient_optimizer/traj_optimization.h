#ifndef __TRAJ_OPTIMIZATION_H__
#define __TRAJ_OPTIMIZATION_H__

#include <pcl/common/common.h>
#include <pcl/io/ply_io.h>
#include <pcl/point_types.h>
#include <pcl/search/kdtree.h>
#include <pcl_ros/point_cloud.h>

#include <sensor_msgs/PointCloud.h>
#include <stdlib.h>
#include <yaml-cpp/yaml.h>
#include <Eigen/Eigen>

#include <regex>
#include <string>
#include <cstdlib>

#include "gradient_optimizer/common.h"
#include "gradient_optimizer/gradient_optimizer.h"

class TrajOptimization
{
public:
    TrajOptimization() = default;
    ~TrajOptimization() = default;
    void loadParam(YAML::Node &cfg);
    void setMapid(int map_id) { map_id_ = map_id; }
    // in world frame
    void getCostAndGradient_v1(ConstRef<Vector<>> traj_coeff, float traj_time, int map_id, Ref<Vector<>> grad, float& cost);
    void getCostAndGradient_v2(ConstRef<Vector<>> traj_coeff, ConstRef<Vector<>> traj_time, int map_id, Ref<Vector<>> grad, float& cost);
    void addKdtree(std::shared_ptr<pcl::search::KdTree<pcl::PointXYZ>> kdtree) { kdtrees_.push_back(kdtree); }
    void addESDFMap(std::shared_ptr<sdf_tools::SignedDistanceField> esdf_map) { esdf_maps_.push_back(esdf_map); }
    void setMapBoundary(const Eigen::Vector3d &min, const Eigen::Vector3d &max)
    {
        map_boundary_min_.push_back(min);
        map_boundary_max_.push_back(max);
    }

private:
    YAML::Node config_;
    int map_id_;

    std::vector<std::shared_ptr<pcl::search::KdTree<pcl::PointXYZ>>> kdtrees_;
    std::vector<std::shared_ptr<sdf_tools::SignedDistanceField>> esdf_maps_;
    std::vector<Eigen::Vector3d> map_boundary_min_, map_boundary_max_;

    double ply_resolution;
};

#endif // __TRAJ_OPTIMIZATION_H__
