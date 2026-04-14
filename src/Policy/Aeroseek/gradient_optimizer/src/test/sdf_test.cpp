#include <ros/ros.h>
#include <arc_utilities/voxel_grid.hpp>
#include <arc_utilities/pretty_print.hpp>
#include "sdf_tools/collision_map.hpp"
#include "sdf_tools/CollisionMap.h"
#include "sdf_tools/sdf.hpp"
#include "sdf_tools/SDF.h"

int main(int argc, char **argv)
{
    // Make a ROS node, which we'll use to publish copies of the data in the CollisionMap and SDF
    // and Rviz markers that allow us to visualize them.
    ros::init(argc, argv, "sdf_tools_tutorial");
    // Get a handle to the current node
    ros::NodeHandle nh;
    // Make a publisher for visualization messages
    ros::Publisher visualization_pub = nh.advertise<visualization_msgs::Marker>("sdf_tools_tutorial_visualization", 1, true);
    // Make a publisher for serialized CollisionMaps
    ros::Publisher collision_map_pub = nh.advertise<sdf_tools::CollisionMap>("collision_map_pub", 1, true);
    // Make a publisher for serialized SDFs
    ros::Publisher sdf_pub = nh.advertise<sdf_tools::SDF>("sdf_pub", 1, true);
    // In preparation, we want to set a couple common paramters
    double resolution = 0.25;
    double x_size = 10.0;
    double y_size = 10.0;
    double z_size = 10.0;
    // Let's center the grid around the origin
    Eigen::Translation3d origin_translation(-5.0, -5.0, -5.0);
    Eigen::Quaterniond origin_rotation(1.0, 0.0, 0.0, 0.0);
    Eigen::Isometry3d origin_transform = origin_translation * origin_rotation;
    std::string frame = "tutorial_frame";
    ///////////////////////////////////
    //// Let's make a CollisionMap ////
    ///////////////////////////////////
    // We pick a reasonable out-of-bounds value
    sdf_tools::COLLISION_CELL oob_cell;
    oob_cell.occupancy = 0.0;
    oob_cell.component = 0; // This should ALWAYS be zero, unless you know exactly what you're doing
    // Instead, we could initialize it like this - the component value is automatically set to 0
    sdf_tools::COLLISION_CELL oob_cell_2(0.0);
    // First, let's make the container
    sdf_tools::CollisionMapGrid collision_map(origin_transform, frame, resolution, x_size, y_size, z_size, oob_cell);
    // Let's set some values
    // This is how you should iterate through the 3D grid's cells
    for (int64_t x_index = 0; x_index < collision_map.GetNumXCells(); x_index++)
    {
        for (int64_t y_index = 0; y_index < collision_map.GetNumYCells(); y_index++)
        {
            for (int64_t z_index = 0; z_index < collision_map.GetNumZCells(); z_index++)
            {
                // Let's make the bottom corner (low x, low y, low z) an object
                if ((x_index < (collision_map.GetNumXCells() / 2)) && (y_index < (collision_map.GetNumYCells() / 2)) && (z_index < (collision_map.GetNumZCells() / 2)))
                {
                    sdf_tools::COLLISION_CELL obstacle_cell(1.0); // Occupancy values > 0.5 are obstacles
                    // collision_map.SetValue(x_index, y_index, z_index, obstacle_cell);
                }
            }
        }
    }
    return 0;
}
