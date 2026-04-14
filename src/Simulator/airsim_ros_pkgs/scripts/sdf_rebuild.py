#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
PointCloud2 → ESDF (Euclidean Signed Distance Field) 重建节点

================================================================================
 SDF 原理总览
================================================================================
SDF (Signed Distance Field，有符号距离场) 是一种三维空间的隐式表示方法。
在空间中的每一个位置 p，SDF 存储该点到最近障碍物表面的"有符号距离"：

    SDF(p) > 0  →  p 在自由空间，距最近障碍物表面 |SDF(p)| 米
    SDF(p) = 0  →  p 恰好位于障碍物表面
    SDF(p) < 0  →  p 在障碍物内部，穿透深度为 |SDF(p)| 米

TSDF (Truncated SDF) 是 SDF 的截断版本，将值限制在 [-trunc, +trunc] 内，
避免无穷大值同时节省内存，广泛用于 KinectFusion、VoxBlox 等系统。

ESDF (Euclidean SDF) 是 SDF 的一个实用子集：
  - 只计算自由空间部分 (SDF ≥ 0)
  - 表示"每个自由体素距最近障碍物表面的距离"
  - 最常用于路径规划的避障代价函数

================================================================================
 本节点的算法: 基于 3D EDT 的增量 ESDF
================================================================================
由于上游节点 (airsim_depth_reconstruct_foxglove) 已经输出了融合后的障碍物
表面点云（而非原始深度图+相机位姿），本节点使用以下流程：

  1. 订阅融合点云 → 离散化为体素，累积障碍物体素字典
  2. 定期（rebuild_rate Hz）触发重建：
     a. 以无人机位置为中心，定义局部地图边界
     b. 筛选地图内的障碍物体素，构建三维二值占据网格
     c. 对占据网格执行 三维欧氏距离变换 (3D EDT)
        scipy.ndimage.distance_transform_edt(occ_grid)：
        → 对每个自由体素(0)，给出到最近占据体素(1)的欧氏距离（体素单位）
        → 占据体素自身距离为 0
     d. 乘以体素尺寸 → 米制 ESDF
     e. 截断到 trunc_dist，过滤 > publish_max_dist 的体素
     f. 发布为 PointCloud2（intensity 字段 = ESDF 值，米）

================================================================================
 订阅话题（输入）
================================================================================
  /reconstruction/pointcloud          sensor_msgs/PointCloud2
      由 airsim_depth_reconstruct_foxglove 节点发布的融合表面点云
      坐标系: map (世界坐标系)

  /airsim_node/drone_1/odom_local_ros nav_msgs/Odometry
      无人机 ROS 坐标系下的里程计，用于：
        - 确定局部 ESDF 地图的中心位置
        - XY 切片的高度参考

================================================================================
 发布话题（输出）
================================================================================
  /sdf/pointcloud     sensor_msgs/PointCloud2
      完整 3D ESDF 体素场
      字段: x, y, z (体素中心世界坐标), intensity (ESDF值，米)
      含义: intensity=0 为障碍物表面，intensity>0 为距表面的距离
      可在 Foxglove/RViz 中用 intensity 着色显示

  /sdf/slice_xy       sensor_msgs/PointCloud2
      无人机当前高度附近的水平 XY 切片（2D 规划辅助可视化）

  /sdf/occupied       sensor_msgs/PointCloud2
      占据体素（障碍物表面点）可视化，intensity=0

================================================================================
 依赖安装
================================================================================
  pip install numpy scipy
  (ROS 标准库: rospy, sensor_msgs, nav_msgs 已内置)
"""

# ============================================================
# 标准库
# ============================================================
from typing import Dict, Tuple

# ============================================================
# 第三方库
# ============================================================
import numpy as np
import rospy
import sensor_msgs.point_cloud2 as pc2
from nav_msgs.msg import Odometry
from scipy.ndimage import distance_transform_edt  # 3D 欧氏距离变换核心函数
from sensor_msgs.msg import PointCloud2, PointField
from std_msgs.msg import Header


# ============================================================
# 工具函数：快速构建 PointCloud2 消息
# ============================================================
def build_xyzi_cloud(
    pts: np.ndarray,          # (N, 4) float32: [x, y, z, intensity]
    header: Header,
) -> PointCloud2:
    """
    将 (N,4) float32 numpy 数组快速打包成 PointCloud2 消息。

    比 pc2.create_cloud + list 快得多，因为直接使用 numpy tobytes()。

    字段布局（每个点16字节）：
      偏移 0  → x         (FLOAT32, 4 bytes)
      偏移 4  → y         (FLOAT32, 4 bytes)
      偏移 8  → z         (FLOAT32, 4 bytes)
      偏移 12 → intensity (FLOAT32, 4 bytes)  ← SDF 值（米）

    参数:
        pts:    (N, 4) float32 数组
        header: ROS 消息头（时间戳+坐标系）

    返回:
        sensor_msgs/PointCloud2 消息
    """
    fields = [
        PointField("x",         0,  PointField.FLOAT32, 1),
        PointField("y",         4,  PointField.FLOAT32, 1),
        PointField("z",         8,  PointField.FLOAT32, 1),
        PointField("intensity", 12, PointField.FLOAT32, 1),
    ]
    msg = PointCloud2()
    msg.header = header
    msg.height = 1                              # 无结构点云（1行N列）
    msg.width = pts.shape[0]                    # 点的数量
    msg.fields = fields
    msg.is_bigendian = False                    # x86 小端序
    msg.point_step = 16                         # 每个点 4*float32 = 16 字节
    msg.row_step = msg.point_step * msg.width   # 单行总字节数
    msg.data = pts.astype(np.float32).tobytes() # 二进制数据
    msg.is_dense = True                         # 无 NaN/Inf
    return msg


# ============================================================
# 主类：ESDF 重建节点
# ============================================================
class SDFRebuilder:
    """
    增量构建 ESDF 并以 PointCloud2 格式发布的 ROS 节点。

    内部数据结构:
      surface_voxels: dict{ (vx,vy,vz) → [位置累加和(3,), 点数] }
        - 用体素坐标为 key，去重并平均多次观测到的同一体素
        - 随飞行时间持续累积（不会删除）

      drone_pos: np.ndarray (3,)
        - 实时更新的无人机世界坐标位置
    """

    def __init__(self):
        """初始化：加载参数、创建订阅/发布者、启动定时器"""

        # ============================================================
        # 加载 ROS 参数（均可通过 roslaunch / rosparam 覆盖）
        # ============================================================

        # --- 输入话题 ---
        self.pc_topic = rospy.get_param(
            "~pc_topic", "/reconstruction/pointcloud"
        )
        # 注意：/reconstruction/pointcloud 由 airsim_depth_reconstruct_foxglove 发布
        # 若未启动该节点，也可直接改为原始点云话题，例如：
        #   /airsim_node/drone_1/front_center/DepthPlanner/pointcloud

        self.odom_topic = rospy.get_param(
            "~odom_topic", "/airsim_node/drone_1/odom_local_ros"
        )

        # --- 输出话题 ---
        self.sdf_topic   = rospy.get_param("~sdf_topic",   "/sdf/pointcloud")
        self.slice_topic = rospy.get_param("~slice_topic", "/sdf/slice_xy")
        self.occ_topic   = rospy.get_param("~occ_topic",   "/sdf/occupied")
        self.frame_id    = rospy.get_param("~frame_id",    "map")

        # --- 体素分辨率 ---
        # 体素尺寸（米）：值越小分辨率越高，但内存/计算量呈立方倍增
        # 经验值：障碍物规划用 0.1~0.3m；大范围地图用 0.3~0.5m
        self.voxel_size = float(rospy.get_param("~voxel_size", 0.2))

        # --- ESDF 截断距离（米）---
        # 超过此距离的自由体素不再精确计算，统一设为 trunc_dist
        # 原因：路径规划只需关注障碍物附近的距离场；过远的区域节省计算
        # 经验值：无人机直径的 3~5 倍，如无人机 0.5m 则设 1.5~2.5m
        self.trunc_dist = float(rospy.get_param("~trunc_dist", 3.0))

        # --- 局部地图尺寸（以无人机为中心的半径，米）---
        # 局部地图 = [drone_x±map_half_x, drone_y±map_half_y, drone_z±map_half_z]
        # 增大范围 → 更大的视野，但 SDF 计算更慢
        self.map_half_x = float(rospy.get_param("~map_half_x", 20.0))
        self.map_half_y = float(rospy.get_param("~map_half_y", 20.0))
        self.map_half_z = float(rospy.get_param("~map_half_z", 10.0))

        # --- SDF 重建频率（Hz）---
        # 3D EDT 对大地图较慢（~0.1s/次 for 200x200x100）
        # 推荐: 0.5~2.0 Hz
        self.rebuild_rate = float(rospy.get_param("~rebuild_rate", 1.0))

        # --- 发布参数 ---
        # 只发布 ESDF ≤ publish_max_dist 的体素（减少发布数据量）
        # 对于规划而言，距障碍物 > 3m 的区域通常不需要精确距离
        self.publish_max_dist = float(rospy.get_param("~publish_max_dist", 2.0))

        # XY 切片厚度（±米），以无人机 Z 坐标为中心
        self.slice_half_z = float(rospy.get_param("~slice_half_z", 0.5))

        # 单次最多发布的点数（防止 ROS 消息过大）
        self.max_pub_pts = int(rospy.get_param("~max_pub_pts", 150000))

        # 最大允许的局部地图体素总数（防止内存溢出）
        # 200m×200m×20m / 0.2³ ≈ 5×10⁷，这已经是内存极限
        self.max_grid_voxels = int(rospy.get_param("~max_grid_voxels", 20_000_000))

        # ============================================================
        # 内部状态变量
        # ============================================================
        # 累积障碍物体素字典
        # key: (vx, vy, vz) 整数体素坐标
        # val: [pos_sum (3,)float64, count (int)]  用于计算体素中心平均位置
        self.surface_voxels: Dict[Tuple[int, int, int], list] = {}

        # 无人机当前世界坐标
        self.drone_pos: np.ndarray = np.zeros(3, dtype=np.float64)
        self.drone_pos_received: bool = False

        # 统计
        self.rebuild_count: int = 0

        # ============================================================
        # 创建 ROS 发布者
        # ============================================================
        # latch=True: 新订阅者上线时立即收到最近一次发布的消息
        self.sdf_pub = rospy.Publisher(
            self.sdf_topic, PointCloud2, queue_size=1, latch=True
        )
        self.slice_pub = rospy.Publisher(
            self.slice_topic, PointCloud2, queue_size=1, latch=True
        )
        self.occ_pub = rospy.Publisher(
            self.occ_topic, PointCloud2, queue_size=1, latch=True
        )

        # ============================================================
        # 创建 ROS 订阅者
        # ============================================================
        rospy.Subscriber(
            self.pc_topic, PointCloud2, self.pc_callback, queue_size=3
        )
        rospy.Subscriber(
            self.odom_topic, Odometry, self.odom_callback, queue_size=10
        )

        # ============================================================
        # 定时器：定期触发 ESDF 重建
        # ============================================================
        period = 1.0 / max(self.rebuild_rate, 0.01)  # 避免除零
        self._timer = rospy.Timer(rospy.Duration(period), self._rebuild_timer_cb)

        rospy.loginfo(
            "[sdf_rebuild] 节点初始化完成\n"
            "  输入点云:  %s\n"
            "  里程计:    %s\n"
            "  体素尺寸:  %.2f m\n"
            "  截断距离:  %.1f m\n"
            "  局部地图:  %.0f x %.0f x %.0f m\n"
            "  重建频率:  %.1f Hz\n"
            "  输出 SDF:  %s\n"
            "  输出切片:  %s",
            self.pc_topic, self.odom_topic,
            self.voxel_size, self.trunc_dist,
            self.map_half_x * 2, self.map_half_y * 2, self.map_half_z * 2,
            self.rebuild_rate,
            self.sdf_topic, self.slice_topic,
        )

    # ============================================================
    # 回调：接收融合点云，离散化为体素并累积
    # ============================================================
    def pc_callback(self, msg: PointCloud2) -> None:
        """
        订阅 /reconstruction/pointcloud，将连续点云离散化为体素字典。

        体素化 (Voxelization) 原理：
          将实数坐标 (x, y, z) 映射到整数体素坐标 (vx, vy, vz)：
            vx = floor(x / voxel_size)
            vy = floor(y / voxel_size)
            vz = floor(z / voxel_size)

          这样在同一体素内（半径 voxel_size 范围内）的所有点，
          都会被合并到同一个字典键下，实现空间去重。

          多次观测到的体素会累加位置，最终取平均得到更准确的体素中心。

        为什么用字典而非数组？
          - 无需预先知道地图边界，支持无限延伸
          - 稀疏存储，只存有障碍物的体素
          - 插入/查找 O(1)

        参数:
            msg: sensor_msgs/PointCloud2，上游发布的融合点云
        """
        try:
            # 从 PointCloud2 提取 xyz，skip_nans=True 自动过滤无效点
            pts_gen = pc2.read_points(
                msg, field_names=("x", "y", "z"), skip_nans=True
            )
            pts = np.fromiter(
                (coord for pt in pts_gen for coord in pt),
                dtype=np.float64,
            )
            if pts.size < 3:
                return
            pts = pts.reshape(-1, 3)  # (N, 3)

            # 体素化：floor(坐标 / 体素尺寸) → 整数体素坐标
            vox_idx = np.floor(pts / self.voxel_size).astype(np.int64)  # (N, 3)

            # 利用 np.unique 批量去重，减少循环次数
            # uniq: 唯一体素坐标 (M, 3)
            # inv:  每个点对应 uniq 中的索引
            uniq, inv = np.unique(vox_idx, axis=0, return_inverse=True)
            inv = inv.reshape(-1)
            cnt_per_vox = np.bincount(inv)  # 每个唯一体素的点数

            # 每个唯一体素的位置累加和
            sum_pos = np.zeros((uniq.shape[0], 3), dtype=np.float64)
            for dim in range(3):
                sum_pos[:, dim] = np.bincount(inv, weights=pts[:, dim])

            # 写入字典
            for k in range(uniq.shape[0]):
                key = (int(uniq[k, 0]), int(uniq[k, 1]), int(uniq[k, 2]))
                if key not in self.surface_voxels:
                    self.surface_voxels[key] = [sum_pos[k].copy(), float(cnt_per_vox[k])]
                else:
                    self.surface_voxels[key][0] += sum_pos[k]
                    self.surface_voxels[key][1] += float(cnt_per_vox[k])

        except Exception as exc:
            rospy.logerr_throttle(5.0, "[sdf_rebuild] pc_callback 异常: %s", str(exc))

    # ============================================================
    # 回调：接收里程计，更新无人机位置
    # ============================================================
    def odom_callback(self, msg: Odometry) -> None:
        """
        更新无人机当前世界坐标。

        里程计提供的位置用于：
          1. 定义 ESDF 局部地图的中心（始终以无人机为中心计算 SDF）
          2. 确定 XY 切片的 Z 坐标
          3. 未来扩展：可用于射线投射确定自由空间符号

        参数:
            msg: nav_msgs/Odometry
              pose.pose.position: 无人机在 map 坐标系下的位置 (x, y, z)
        """
        p = msg.pose.pose.position
        self.drone_pos = np.array([p.x, p.y, p.z], dtype=np.float64)
        self.drone_pos_received = True

    # ============================================================
    # 定时器回调：触发 ESDF 重建
    # ============================================================
    def _rebuild_timer_cb(self, event) -> None:
        """
        由 ROS Timer 定期触发（rebuild_rate Hz）。
        检查前置条件后调用核心重建函数。
        """
        if not self.drone_pos_received:
            rospy.logwarn_throttle(5.0, "[sdf_rebuild] 等待里程计数据...")
            return

        if len(self.surface_voxels) < 10:
            rospy.logwarn_throttle(
                5.0, "[sdf_rebuild] 表面体素不足 (%d)，等待点云累积...",
                len(self.surface_voxels),
            )
            return

        try:
            self._rebuild_esdf()
        except Exception as exc:
            rospy.logerr("[sdf_rebuild] ESDF 重建异常: %s", str(exc))

    # ============================================================
    # 核心算法：3D EDT → ESDF → PointCloud2
    # ============================================================
    def _rebuild_esdf(self) -> None:
        """
        核心算法：从累积障碍物体素构建 3D ESDF 并发布。

        ============================================================
        算法步骤详解
        ============================================================

        步骤 1: 确定局部地图边界
        ─────────────────────────
          以无人机当前位置为中心，扩展 map_half_{x,y,z} 形成长方体地图范围：
            map_min = drone_pos - [map_half_x, map_half_y, map_half_z]
            map_max = drone_pos + [map_half_x, map_half_y, map_half_z]

          地图体素数量：
            nx = ceil((map_max_x - map_min_x) / voxel_size) + 1
            ny = ...
            nz = ...

        步骤 2: 筛选局部障碍物点
        ─────────────────────────
          遍历 surface_voxels，只保留世界坐标落在 [map_min, map_max] 内的体素。
          对每个体素取位置累加和的平均值作为代表坐标。

        步骤 3: 构建三维二值占据网格
        ─────────────────────────────
          将筛选出的障碍物世界坐标 (x, y, z) 映射到局部体素索引 (i, j, k)：
            i = floor((x - map_min_x) / voxel_size)  ∈ [0, nx-1]
            j = floor((y - map_min_y) / voxel_size)  ∈ [0, ny-1]
            k = floor((z - map_min_z) / voxel_size)  ∈ [0, nz-1]

          创建三维布尔数组 occ_grid (nx, ny, nz)：
            occ_grid[i, j, k] = True   ← 障碍物体素（已观测到障碍物）
            occ_grid[i, j, k] = False  ← 自由/未知体素

        步骤 4: 三维欧氏距离变换 (3D EDT)
        ─────────────────────────────────
          scipy.ndimage.distance_transform_edt(input) 的真实语义（关键！）：
            - 对"非零(True/前景)"元素：输出到最近"零(False/背景)"元素的欧氏距离
            - 对"零(False/背景)"元素本身：输出距离 = 0（它本身就是背景）

          陷阱：如果直接传入 occ_grid（True=障碍，False=自由）：
            - 障碍体素(True=非零=前景) → 输出到最近自由体素的距离（我们不需要）
            - 自由体素(False=零=背景)  → 输出 0（全部为 0，只有两个颜色！）
            这是错误的，会导致所有自由空间 intensity 都是 0。

          正确做法：传入取反后的 ~occ_grid（True=自由，False=障碍）：
            - 自由体素(~occ=True=非零=前景) → 输出到最近障碍体素的距离 ✓
            - 障碍体素(~occ=False=零=背景) → 输出 0 ✓

          等价于：
            ESDF(p) = min_{s ∈ occupied} ||p - s||_2   (体素单位)

          这正是 ESDF 的定义！

          转换为米制：
            esdf_meters[i,j,k] = edt_voxels[i,j,k] * voxel_size

          复杂度分析：
            - EDT 使用分离轴算法，时间复杂度 O(N) 其中 N=nx*ny*nz
            - 对于 200x200x50 的网格（0.2m体素）≈ 2×10⁶ 体素，约 0.05~0.2s

        步骤 5: 截断和过滤
        ───────────────────
          ESDF 截断：将 > trunc_dist 的值设为 trunc_dist
            → 节省内存，远离障碍物的区域不需要精确距离

          过滤：只保留 ESDF ≤ publish_max_dist 的体素用于发布
            → 减少 ROS 消息大小，Foxglove/RViz 显示更清晰

        步骤 6: 转换为世界坐标并发布
        ────────────────────────────
          体素中心的世界坐标：
            x = map_min_x + (i + 0.5) * voxel_size
            y = map_min_y + (j + 0.5) * voxel_size
            z = map_min_z + (k + 0.5) * voxel_size

          注意：+0.5 是为了取体素中心而非体素角点

          发布格式：PointCloud2，字段 [x, y, z, intensity]
            intensity = ESDF 值（米），0=障碍物表面，>0=自由空间距离
        """
        stamp = rospy.Time.now()
        drone = self.drone_pos.copy()  # 线程安全拷贝

        # ── 步骤1: 定义局部地图范围 ──────────────────────────────────
        map_min = drone - np.array([self.map_half_x, self.map_half_y, self.map_half_z])
        map_max = drone + np.array([self.map_half_x, self.map_half_y, self.map_half_z])

        # 计算地图体素数量（每个轴）
        # ceil 确保边界不被截断；+1 防止浮点误差导致越界
        nx = int(np.ceil((map_max[0] - map_min[0]) / self.voxel_size)) + 1
        ny = int(np.ceil((map_max[1] - map_min[1]) / self.voxel_size)) + 1
        nz = int(np.ceil((map_max[2] - map_min[2]) / self.voxel_size)) + 1

        # 安全检查：防止内存溢出
        n_total = nx * ny * nz
        if n_total > self.max_grid_voxels:
            rospy.logwarn_throttle(
                5.0,
                "[sdf_rebuild] 地图过大 (%dx%dx%d=%d 体素，超过上限 %d)。"
                "请减小 map_half_{x,y,z} 或增大 voxel_size。",
                nx, ny, nz, n_total, self.max_grid_voxels,
            )
            return

        # ── 步骤2: 筛选局部范围内的障碍物点 ─────────────────────────
        # 将体素字典中的所有体素坐标批量转换为 numpy 数组
        keys_arr = np.array(list(self.surface_voxels.keys()), dtype=np.int64)  # (M, 3)

        # 重新计算每个体素的代表世界坐标（累加平均）
        all_pos = np.zeros((len(self.surface_voxels), 3), dtype=np.float64)
        for idx_k, (_, val) in enumerate(self.surface_voxels.items()):
            all_pos[idx_k] = val[0] / val[1]  # pos_sum / count

        # 布尔掩码：世界坐标在 [map_min, map_max] 范围内
        in_map = (
            (all_pos[:, 0] >= map_min[0]) & (all_pos[:, 0] <= map_max[0]) &
            (all_pos[:, 1] >= map_min[1]) & (all_pos[:, 1] <= map_max[1]) &
            (all_pos[:, 2] >= map_min[2]) & (all_pos[:, 2] <= map_max[2])
        )
        occ_world = all_pos[in_map]  # (Mlocal, 3) 局部地图内的障碍物世界坐标

        if occ_world.shape[0] < 3:
            rospy.logwarn_throttle(
                5.0,
                "[sdf_rebuild] 局部地图内障碍物点不足 (%d)，跳过重建。",
                occ_world.shape[0],
            )
            return

        # ── 步骤3: 构建三维二值占据网格 ──────────────────────────────
        # 将障碍物世界坐标映射到局部体素整数索引
        # idx = floor((pos - map_min) / voxel_size)
        occ_local_idx = np.floor(
            (occ_world - map_min) / self.voxel_size
        ).astype(np.int64)  # (Mlocal, 3)

        # 夹取到合法范围（防止浮点误差导致越界）
        occ_local_idx[:, 0] = np.clip(occ_local_idx[:, 0], 0, nx - 1)
        occ_local_idx[:, 1] = np.clip(occ_local_idx[:, 1], 0, ny - 1)
        occ_local_idx[:, 2] = np.clip(occ_local_idx[:, 2], 0, nz - 1)

        # 创建三维布尔占据网格
        # True  = 障碍物（表面点）
        # False = 自由/未知空间
        occ_grid = np.zeros((nx, ny, nz), dtype=bool)
        occ_grid[
            occ_local_idx[:, 0],
            occ_local_idx[:, 1],
            occ_local_idx[:, 2],
        ] = True

        # 统计占据率（用于日志）
        occ_ratio = occ_grid.sum() / n_total

        # ── 步骤4: 3D 欧氏距离变换 (EDT) → ESDF ─────────────────────
        # scipy distance_transform_edt 对非零元素计算到最近零元素的距离，零元素输出 0。
        # 传入 ~occ_grid（取反）：
        #   ~occ_grid = True  → 自由体素（非零前景）→ 输出到最近障碍体素的距离（体素数）
        #   ~occ_grid = False → 障碍体素（零背景）  → 输出 0
        # 这样 intensity 的取值为 0, 0.2, 0.4, ..., publish_max_dist，呈连续梯度。
        edt_voxels = distance_transform_edt(~occ_grid)  # (nx,ny,nz) float64，体素单位

        # 转换为米
        esdf_meters = (edt_voxels * self.voxel_size).astype(np.float32)  # (nx,ny,nz)

        # 截断：超过 trunc_dist 的值设为 trunc_dist
        # （对远离障碍物的区域，我们只需知道它"足够安全"，不需要精确值）
        np.minimum(esdf_meters, self.trunc_dist, out=esdf_meters)

        # ── 步骤5: 筛选需要发布的体素 ────────────────────────────────
        # 只发布距离障碍物 ≤ publish_max_dist 的体素
        # 包含：占据体素(dist=0) + 紧邻自由体素(0 < dist ≤ publish_max_dist)
        pub_mask = esdf_meters <= self.publish_max_dist  # (nx,ny,nz) bool

        # 获取满足条件的体素的局部索引
        ii, jj, kk = np.where(pub_mask)  # 各轴索引数组

        if len(ii) == 0:
            rospy.logwarn_throttle(
                5.0,
                "[sdf_rebuild] publish_max_dist=%.1fm 范围内无体素，"
                "请增大 publish_max_dist 或检查点云。",
                self.publish_max_dist,
            )
            return

        esdf_vals = esdf_meters[ii, jj, kk]  # 对应 ESDF 值 (N_pub,)

        # ── 步骤6: 转换为世界坐标 + 打包为 PointCloud2 ───────────────
        # 体素中心的世界坐标：局部最小角 + (索引 + 0.5) * 体素尺寸
        # +0.5 将体素角点偏移到体素中心
        pub_x = (map_min[0] + (ii + 0.5) * self.voxel_size).astype(np.float32)
        pub_y = (map_min[1] + (jj + 0.5) * self.voxel_size).astype(np.float32)
        pub_z = (map_min[2] + (kk + 0.5) * self.voxel_size).astype(np.float32)

        # 拼接为 (N_pub, 4) float32 数组：[x, y, z, intensity(=ESDF)]
        pub_pts = np.column_stack([pub_x, pub_y, pub_z, esdf_vals])  # (N_pub, 4)

        # 降采样：如果点数超过上限
        n_pub = pub_pts.shape[0]
        if n_pub > self.max_pub_pts:
            step = int(np.ceil(n_pub / self.max_pub_pts))
            pub_pts = pub_pts[::step]

        # 构建消息头
        header = Header()
        header.stamp = stamp
        header.frame_id = self.frame_id

        # ── 发布完整 3D ESDF ──────────────────────────────────────────
        sdf_msg = build_xyzi_cloud(pub_pts, header)
        self.sdf_pub.publish(sdf_msg)

        # ── 发布 XY 水平切片 ──────────────────────────────────────────
        # 提取无人机高度 ±slice_half_z 范围内的体素（适合 2D 路径规划可视化）
        drone_z = drone[2]
        slice_mask = (
            (pub_pts[:, 2] >= drone_z - self.slice_half_z) &
            (pub_pts[:, 2] <= drone_z + self.slice_half_z)
        )
        if np.any(slice_mask):
            slice_msg = build_xyzi_cloud(pub_pts[slice_mask], header)
            self.slice_pub.publish(slice_msg)

        # ── 发布占据体素可视化 ────────────────────────────────────────
        # intensity=0 便于在 Foxglove 中用颜色区分障碍物与自由空间
        if occ_world.shape[0] > 0:
            # 降采样到 max_pub_pts//4 个点
            occ_n = min(occ_world.shape[0], self.max_pub_pts // 4)
            step_occ = max(1, occ_world.shape[0] // occ_n)
            occ_sub = occ_world[::step_occ]
            occ_pts = np.column_stack([
                occ_sub.astype(np.float32),
                np.zeros(occ_sub.shape[0], dtype=np.float32),  # intensity=0
            ])
            occ_msg = build_xyzi_cloud(occ_pts, header)
            self.occ_pub.publish(occ_msg)

        self.rebuild_count += 1
        rospy.loginfo_throttle(
            2.0,
            "[sdf_rebuild] 重建 #%d | 全局体素=%d 局部障碍=%d | "
            "网格=%dx%dx%d(占据率=%.1f%%) | "
            "发布=%d pts (max_dist=%.1fm) | 体素=%.2fm 截断=%.1fm",
            self.rebuild_count,
            len(self.surface_voxels),
            occ_world.shape[0],
            nx, ny, nz,
            occ_ratio * 100,
            pub_pts.shape[0],
            self.publish_max_dist,
            self.voxel_size,
            self.trunc_dist,
        )

    # ============================================================
    # 进入 ROS 事件循环
    # ============================================================
    def spin(self):
        """进入 ROS spin 循环，等待回调"""
        rospy.spin()


# ============================================================
# 主函数入口
# ============================================================
def main():
    """节点主函数"""
    rospy.init_node("sdf_rebuild")
    node = SDFRebuilder()
    node.spin()


if __name__ == "__main__":
    main()
