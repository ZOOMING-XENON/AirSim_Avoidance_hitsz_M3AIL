#ifndef __TRAJ_OPTIMIZATION_BRIDGE_H__
#define __TRAJ_OPTIMIZATION_BRIDGE_H__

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
#include <memory>
#include <cstdlib>

#include "gradient_optimizer/common.h"
#include "gradient_optimizer/traj_optimization.h"

std::shared_ptr<sdf_tools::SignedDistanceField> SdfConstruction(pcl::PointCloud<pcl::PointXYZ>::Ptr cloud, Eigen::Vector3d &map_boundary_min_sdf,
                                                                Eigen::Vector3d &map_boundary_max_sdf, double resolution_sdf);


class TrajOptimizationBridge
{
public:
    TrajOptimizationBridge();
    ~TrajOptimizationBridge() = default;
    int extract_number(const std::string &filename);
    void readPlyFile(const std::string &file_path);
    void getCostAndGradientBatch_v1(ConstRef<MatrixRowMajor<>> traj_coeff, ConstRef<FloatVector<>> traj_time, ConstRef<IntVector<>> map_id, Ref<MatrixRowMajor<>> grads, Ref<Vector<>> costs);
    void getCostAndGradientBatch_v2(ConstRef<MatrixRowMajor<>> traj_coeff, ConstRef<MatrixRowMajor<>> traj_time, ConstRef<IntVector<>> map_id, Ref<MatrixRowMajor<>> grads, Ref<Vector<>> costs);
    
private:
    YAML::Node config_;
    int num_batches_;
    int num_threads_;
    int num_waypoints_;
    double ply_resolution;
    std::vector<std::unique_ptr<TrajOptimization>> traj_optimizers_;
};

#endif // __TRAJ_OPTIMIZATION_BRIDGE_H__