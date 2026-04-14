#include <omp.h>
#include "gradient_optimizer/traj_optimization_bridge.h"

std::shared_ptr<sdf_tools::SignedDistanceField> SdfConstruction(pcl::PointCloud<pcl::PointXYZ>::Ptr cloud, Eigen::Vector3d &map_boundary_min_sdf,
                                                                Eigen::Vector3d &map_boundary_max_sdf, double resolution_sdf)
{
    pcl::PointXYZ min, max;
    pcl::getMinMax3D(*cloud, min, max);
    std::cout << "Min: " << min << ", Max: " << max << std::endl;
    // sdf collision map parameter
    const double x_size = max.x - min.x;
    const double z_size = max.z - min.z;
    const double y_size = max.y - min.y;
    Eigen::Translation3d origin_translation(min.x, min.y, min.z);
    Eigen::Quaterniond origin_rotation(1.0, 0.0, 0.0, 0.0);
    const Eigen::Isometry3d origin_transform = origin_translation * origin_rotation;
    const std::string frame = "world_ros";
    map_boundary_min_sdf = Eigen::Vector3d(min.x, min.y, min.z);
    map_boundary_max_sdf = Eigen::Vector3d(max.x, max.y, max.z);

    // create map
    sdf_tools ::COLLISION_CELL cell;
    cell.occupancy = 0.0;
    cell.component = 0;
    const sdf_tools::COLLISION_CELL oob_cell = cell;
    sdf_tools::CollisionMapGrid collision_map(origin_transform, frame, resolution_sdf, x_size, y_size, z_size, oob_cell);

    std::cout << "Generate map..." << std::endl;
    sdf_tools::COLLISION_CELL obstacle_cell(1.0);

    for (int i = 0; i < cloud->points.size(); i++)
    {
        pcl::PointXYZ pt = cloud->points[i];
        collision_map.Set(pt.x, pt.y, pt.z, obstacle_cell);
    }

    // Build the signed distance field
    float oob_value = INFINITY;
    std::pair<sdf_tools::SignedDistanceField, std::pair<double, double>> sdf_with_extrema = collision_map.ExtractSignedDistanceField(oob_value);

    sdf_tools::SignedDistanceField sdf_for_traj_optimization = sdf_with_extrema.first;
    std::cout << "Signed Distance Field Build!" << std::endl;
    return std::make_shared<sdf_tools::SignedDistanceField>(sdf_for_traj_optimization);
}

TrajOptimizationBridge::TrajOptimizationBridge()
{
    // Load configuration file
    std::string config_file_path = "src/Policy/Aeroseek/config/config_.yaml";
    config_file_path = YAML::LoadFile(config_file_path)["config"].as<std::string>();
    config_ = YAML::LoadFile(config_file_path);
    num_batches_ = config_["num_batches"].as<int>() * config_["traj_num"].as<int>();
    num_threads_ = config_["num_threads"].as<int>();
    num_waypoints_ = config_["waypoints_num"].as<int>();
    ply_resolution = config_["ply_resolution"].as<double>();
    std::cout << "Number of batches: " << num_batches_ << ", Number of threads: " << num_threads_ << ", Number of wps: " << num_waypoints_ << std::endl;
    omp_set_num_threads(num_threads_);
    for (int i = 0; i < num_batches_; i++)
    {
        traj_optimizers_.push_back(std::make_unique<TrajOptimization>());
        traj_optimizers_[i]->loadParam(config_);
    }
    readPlyFile(config_["ply_file_path"].as<std::string>());
}

void TrajOptimizationBridge::readPlyFile(const std::string &file_path)
{
    std::vector<std::string> ply_files;
    for (const auto &entry : boost::filesystem::directory_iterator(file_path))
    {
        if (boost::filesystem::is_regular_file(entry) && entry.path().extension() == ".ply")
        {
            ply_files.push_back(entry.path().string());
        }
    }
    // Sort according to the number of the filename.
    std::sort(ply_files.begin(), ply_files.end(), [this](const std::string &a, const std::string &b)
              { return extract_number(boost::filesystem::path(a).filename().string()) < extract_number(boost::filesystem::path(b).filename().string()); });

    for (auto ply_file : ply_files)
    {
        std::cout << "load ply file: " << ply_file << std::endl;
        pcl::search::KdTree<pcl::PointXYZ> kdtree;
        pcl::PointCloud<pcl::PointXYZ>::Ptr cloud(new pcl::PointCloud<pcl::PointXYZ>);
        pcl::io::loadPLYFile<pcl::PointXYZ>(ply_file, *cloud);
        // KDtree, for collision detection
        kdtree.setInputCloud(cloud);
        // ESDF, for gradient calculation
        Eigen::Vector3d map_boundary_min, map_boundary_max;
        std::shared_ptr<sdf_tools::SignedDistanceField> esdf_map = SdfConstruction(cloud, map_boundary_min, map_boundary_max, ply_resolution);
        for (int i = 0; i < num_batches_; i++)
        {
            traj_optimizers_[i]->addKdtree(std::make_shared<pcl::search::KdTree<pcl::PointXYZ>>(kdtree));
            traj_optimizers_[i]->addESDFMap(esdf_map);
            traj_optimizers_[i]->setMapBoundary(map_boundary_min, map_boundary_max);
        }
    }
}
int TrajOptimizationBridge::extract_number(const std::string &filename)
{
    std::regex number_regex("(\\d+)\\.ply");
    std::smatch match;
    if (std::regex_search(filename, match, number_regex))
    {
        return std::stoi(match[1]);
    }
    return -1; // If no number is found, return -1
}
void TrajOptimizationBridge::getCostAndGradientBatch_v1(ConstRef<MatrixRowMajor<>> traj_coeff, ConstRef<FloatVector<>> traj_time, ConstRef<IntVector<>> map_id, Ref<MatrixRowMajor<>> grads, Ref<Vector<>> costs)
{
#pragma omp parallel for
    for (int batch_id = 0; batch_id < num_batches_; batch_id++)
    {
        traj_optimizers_[batch_id]->getCostAndGradient_v1(
            traj_coeff.row(batch_id),
            traj_time[batch_id],
            map_id[batch_id],
            grads.row(batch_id),
            costs[batch_id]);
    }
}
void TrajOptimizationBridge::getCostAndGradientBatch_v2(ConstRef<MatrixRowMajor<>> traj_coeff, ConstRef<MatrixRowMajor<>> traj_time, ConstRef<IntVector<>> map_id, Ref<MatrixRowMajor<>> grads, Ref<Vector<>> costs)
{
#pragma omp parallel for
    for (int batch_id = 0; batch_id < num_batches_; batch_id++)
    {
        traj_optimizers_[batch_id]->getCostAndGradient_v2(
            traj_coeff.row(batch_id),
            traj_time.row(batch_id),
            map_id[batch_id],
            grads.row(batch_id),
            costs[batch_id]);
    }
}