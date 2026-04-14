import rospy
import numpy as np
import open3d as o3d
from std_msgs.msg import Header
from sensor_msgs.msg import PointCloud2
import sensor_msgs.point_cloud2 as pc2
from nav_msgs.msg import Odometry, Path
from geometry_msgs.msg import PoseStamped

# roslaunch foxglove_bridge foxglove_bridge.launch

class PCDAndTrajectoryPublisher:
    def __init__(self):
        rospy.init_node("pcd_and_traj_publisher", anonymous=True)

        # ===== 参数 =====
        self.pcd_file = rospy.get_param("~pcd_file", "/mnt/c/Users/HITSZ/Desktop/scans.pcd")
        self.frame_id = rospy.get_param("~frame_id", "world_ros")
        self.odom_topic = rospy.get_param("~odom_topic", "/vins_fusion/imu_propagate")
        self.save_distance = rospy.get_param("~save_distance", 0.5)  # 位移阈值，默认0.5m

        # ===== Publisher =====
        self.cloud_pub = rospy.Publisher("cropped_cloud", PointCloud2, queue_size=1)
        self.path_pub = rospy.Publisher("trajectory", Path, queue_size=1)

        # ===== Subscriber =====
        rospy.Subscriber(self.odom_topic, Odometry, self.odom_callback)

        # ===== Path 初始化 =====
        self.path = Path()
        self.path.header.frame_id = self.frame_id
        self.last_pos = None  # 上一次记录的位置

        # ===== 处理点云 =====
        self.process_pointcloud()

    def process_pointcloud(self):
        # 读取 PCD
        pcd = o3d.io.read_point_cloud(self.pcd_file)
        points = np.asarray(pcd.points)

        # 打印原始点云范围
        x_min, y_min, z_min = points.min(axis=0)
        x_max, y_max, z_max = points.max(axis=0)
        rospy.loginfo("Raw PointCloud range:")
        rospy.loginfo("x: [%.2f, %.2f]" % (x_min, x_max))
        rospy.loginfo("y: [%.2f, %.2f]" % (y_min, y_max))
        rospy.loginfo("z: [%.2f, %.2f]" % (z_min, z_max))
        rospy.loginfo("Original point count: %d" % points.shape[0])

        # ===== 1. 体素降采样 =====
        voxel_size = 0.1  # 体素大小，单位 m (可以调节)
        pcd = pcd.voxel_down_sample(voxel_size=voxel_size)
        points = np.asarray(pcd.points)
        rospy.loginfo("Downsampled point count: %d" % points.shape[0])
        
        # 裁剪范围
        x_min, y_min, z_min = -10, -10, -2
        x_max, y_max, z_max =  10,  10,  2
        mask = (
            (points[:, 0] >= x_min) & (points[:, 0] <= x_max) &
            (points[:, 1] >= y_min) & (points[:, 1] <= y_max) &
            (points[:, 2] >= z_min) & (points[:, 2] <= z_max)
        )
        points = points[mask]

        # 加偏移量
        offset = np.array([5.0, 2.0, 0.5])
        points = points + offset

        # 转 ROS 点云
        header = Header()
        header.frame_id = self.frame_id
        self.ros_cloud = pc2.create_cloud_xyz32(header, points)
        self.k = 10000
        self.b = 0
        self.t = 0

    def odom_callback(self, msg):
        # 当前 UAV 位置
        self.t += 1
        z_offset = self.k * self.t + self.b
        print(z_offset)
        x = msg.pose.pose.position.x
        y = msg.pose.pose.position.y
        z = msg.pose.pose.position.z
        current_pos = np.array([x, y, z + z_offset])

        # 如果是第一个点，或者位置变化超过阈值
        if self.last_pos is None or np.linalg.norm(current_pos - self.last_pos) >= self.save_distance:
            pose = PoseStamped()
            pose.header = msg.header
            pose.header.frame_id = self.frame_id
            pose.pose = msg.pose.pose
            pose.pose.position.z = current_pos[-1]

            self.path.header.stamp = rospy.Time.now()
            self.path.poses.append(pose)
            self.path_pub.publish(self.path)

            self.last_pos = current_pos

    def run(self):
        rate = rospy.Rate(1)  # 1Hz 发布点云
        while not rospy.is_shutdown():
            self.ros_cloud.header.stamp = rospy.Time.now()
            self.cloud_pub.publish(self.ros_cloud)
            rate.sleep()

if __name__ == "__main__":
    try:
        node = PCDAndTrajectoryPublisher()
        node.run()
    except rospy.ROSInterruptException:
        pass
