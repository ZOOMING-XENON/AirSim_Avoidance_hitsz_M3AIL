#!/usr/bin/env python3
"""
点云融合 / 静态场景扫描节点（ROS1）

核心算法完全参照 test2.py fit_7th_order_polynomial 的编码范式移植：

  test2.py 范式                         本文件对应实现
  ─────────────────────────────────────────────────────────────
  fit_7th_order_polynomial(...)         build_camera_projector(...)
  start_state [pos, vel, acc]           camera_intrinsics [fx, fy, cx, cy]
  end_state   [pos, vel, acc]           image_shape [height, width]
  middle_states [[t, pos, vel], ...]    depth_range [min_depth, max_depth]
  T_total                               downsample_step
  A = np.zeros((8,8)); b = np.zeros(8) A = np.zeros((3,3)); b = np.eye(3)
  逐行填写 A[row_idx, :]               逐行填写内参方程组 A[row_idx, :]
  np.linalg.solve(A, b) → coeffs       np.linalg.solve(A, b) → K_inv
  return np.poly1d(coeffs)             return backproject 可调用函数
  poly(t_values)                        backproject(depth_img)
  ─────────────────────────────────────────────────────────────
  build_rigid_transform_matrix(...)
  translation [tx, ty, tz]  → start_state 对应
  quaternion  [qx,qy,qz,qw] → end_state 对应
  逐行填写 T[row_idx, 3] = t_i         （类比 A[row_idx, :]）

订阅 Topic（与 settings.json drone_1 / front_center 配置严格对应）：
  /airsim_node/drone_1/front_center/DepthPlanner          — 深度图
  /airsim_node/drone_1/front_center/DepthPlanner/camera_info — 内参
  /airsim_node/drone_1/odom_local_ros                     — 里程计（时间对齐）
"""
import rospy
import numpy as np
import tf2_ros
from sensor_msgs.msg import PointCloud2, Image, CameraInfo
from sensor_msgs import point_cloud2
from nav_msgs.msg import Odometry
from std_msgs.msg import Header
from cv_bridge import CvBridge
from message_filters import Subscriber, ApproximateTimeSynchronizer


# ===========================================================
# ===== 核心函数 1：相机反投影器构建 =========================
# ===========================================================
def build_camera_projector(camera_intrinsics, image_shape, depth_range, downsample_step=3):
    """
    构建深度图 → 相机系三维点的反投影可调用函数。

    参数结构完全参照 test2.py fit_7th_order_polynomial：
      camera_intrinsics : list [fx, fy, cx, cy]       ← 对应 start_state / end_state
      image_shape       : list [height, width]         ← 对应 T_total（定义像素域范围）
      depth_range       : list [min_depth, max_depth]  ← 对应可行域约束
      downsample_step   : int                          ← 像素格网步长

    返回
    ----
    callable : backproject(depth_img) → ndarray (M, 3) 或 None
               调用方式类比 test2.py 中的 poly(t_values)
    """

    # -------- 输入验证（类比 test2.py 对 start/end state 长度及约束数量的校验）--------
    if len(camera_intrinsics) != 4:
        raise ValueError("camera_intrinsics 必须包含 [fx, fy, cx, cy] 四个参数。")
    if len(image_shape) != 2:
        raise ValueError("image_shape 必须为 [height, width] 两个参数。")
    if len(depth_range) != 2:
        raise ValueError("depth_range 必须为 [min_depth, max_depth] 两个参数。")

    num_equations = 3   # 内参矩阵 K 是 3×3，共 3 个投影方程
    if num_equations != 3:
        raise ValueError("相机内参方程组阶数错误，必须为 3。")

    fx, fy, cx, cy       = camera_intrinsics
    img_h, img_w         = image_shape
    min_depth, max_depth = depth_range

    if min_depth >= max_depth:
        raise ValueError("depth_range[0] (min) 必须严格小于 depth_range[1] (max)。")

    # -------- 建立内参方程组 A · x = b（类比 test2.py：A = np.zeros((8,8)); b = np.zeros(8)）--------
    #
    # 针孔相机投影：K @ [X/Z, Y/Z, 1]^T = [u, v, 1]^T
    # 求 K_inv 等价于解 K @ K_inv = I，即 A @ X = b，其中 A=K，b=I（单位矩阵各列）。
    #
    A = np.zeros((num_equations, num_equations))
    b = np.eye(num_equations)   # 右端向量矩阵：K @ K_inv = I
    row_idx = 0

    # 行 0：水平方向（u 轴）投影约束 → u = fx*(X/Z) + cx
    # 类比 test2.py：for i in range(8): A[row_idx, i] = p(0, i)
    A[row_idx, :] = [fx,   0.0,  cx]
    row_idx += 1

    # 行 1：垂直方向（v 轴）投影约束 → v = fy*(Y/Z) + cy
    A[row_idx, :] = [0.0,  fy,   cy]
    row_idx += 1

    # 行 2：齐次归一化约束 → 1 = 1
    A[row_idx, :] = [0.0,  0.0,  1.0]
    row_idx += 1

    # -------- 求解线性方程组（类比 test2.py：coeffs = np.linalg.solve(A, b)）--------
    try:
        K_inv = np.linalg.solve(A, b)   # shape (3, 3)，K_inv = K^{-1}
    except np.linalg.LinAlgError:
        rospy.logerr("警告：内参矩阵为奇异矩阵，无法求逆（fx 或 fy 为零？）")
        return None

    # -------- 预建下采样像素格网（类比 test2.py 中 t_values = np.linspace(0, T_total, 100)）--------
    # 像素坐标 [u, v] 扮演"时间点"的角色；P_homo 的每列 = [u, v, 1]^T
    us     = np.arange(0, img_w, downsample_step, dtype=np.float64)
    vs     = np.arange(0, img_h, downsample_step, dtype=np.float64)
    uu, vv = np.meshgrid(us, vs)
    ones   = np.ones(uu.size, dtype=np.float64)
    P_homo = np.vstack([uu.ravel(), vv.ravel(), ones])   # (3, N_sub)

    # -------- 预计算方向向量矩阵（类比 test2.py 返回 np.poly1d(coeffs)：存储好系数）--------
    # rays[:, i] = K_inv @ [u_i, v_i, 1]^T
    # 给定深度 z_i，三维点 = rays[:, i] * z_i
    # 类比 poly1d：poly(t) 时只需 np.polyval(coeffs, t)，此处只需 rays * z
    rays = K_inv @ P_homo   # (3, N_sub)，一次预算，后续永久复用

    # -------- 返回可调用反投影函数（类比 test2.py：return np.poly1d(coeffs)）--------
    def backproject(depth_img):
        """
        深度图（float32 H×W）→ 相机光学系三维点 (M, 3)，或 None（无有效点）。

        调用方式类比 test2.py 中的 poly(t_values) 或 np.polyder(poly, 1)(t_values)：
          points_cam = backproject(depth_img)  # 直接调用，得到 (M, 3)

        坐标系约定（ROS 光学帧，与 airsim_ros_pkgs TF 一致）：
          col 0 = X 右，col 1 = Y 下，col 2 = Z 前（景深方向）
        不对任何轴做符号修正——K_inv 的输出已是光学帧，TF 负责所有后续旋转。
        """
        depth_sub = depth_img[::downsample_step, ::downsample_step]
        z = depth_sub.ravel().astype(np.float64)

        mask = (z > min_depth) & (z < max_depth) & (~np.isnan(z))
        if not np.any(mask):
            return None

        # 矩阵乘：方向向量 × 深度 → 三维点（类比 poly(t) 的向量化求值）
        return (rays[:, mask] * z[mask]).T   # (M, 3)

    return backproject


# ===========================================================
# ===== 核心函数 2：刚体变换矩阵构建 =========================
# ===========================================================
def build_rigid_transform_matrix(translation, quaternion):
    """
    从平移向量和四元数构建 4×4 齐次变换矩阵。

    参数结构参照 test2.py：显式分离两类参数，逐行（row_idx）填写矩阵。
      translation : list [tx, ty, tz]      ← 对应 test2.py start_state
      quaternion  : list [qx, qy, qz, qw]  ← 对应 test2.py end_state

    返回
    ----
    ndarray (4, 4)  齐次变换矩阵 T
    """

    # -------- 输入验证（类比 test2.py len(start_state) != 3）--------
    if len(translation) != 3:
        raise ValueError("translation 必须为 [tx, ty, tz] 三个参数。")
    if len(quaternion) != 4:
        raise ValueError("quaternion 必须为 [qx, qy, qz, qw] 四个参数。")

    from tf.transformations import quaternion_matrix

    qx, qy, qz, qw = quaternion
    tx, ty, tz      = translation

    # -------- 逐行填写 4×4 矩阵（类比 test2.py 逐行 A[row_idx, :] = [...]）--------
    # quaternion_matrix 先填好旋转部分（左上 3×3）；再逐行写入平移（第 4 列）
    T = quaternion_matrix([qx, qy, qz, qw])   # (4, 4)，旋转已就位
    row_idx = 0

    T[row_idx, 3] = tx;  row_idx += 1   # 行 0：[R00, R01, R02, tx]
    T[row_idx, 3] = ty;  row_idx += 1   # 行 1：[R10, R11, R12, ty]
    T[row_idx, 3] = tz;  row_idx += 1   # 行 2：[R20, R21, R22, tz]
    # 行 3 由 quaternion_matrix 已置为 [0, 0, 0, 1]，无需修改

    return T


# ===========================================================
# ===== ROS 顶层节点 =========================================
# ===========================================================
class StaticSceneScanner:
    """
    订阅 AirSim 深度图 / 相机内参 / 里程计，近似时间同步后：
      1. 调用 build_camera_projector() 获得反投影函数（类比 test2.py 调用 fit_...）；
      2. backproject(depth_img) 得到相机系点云（类比 poly(t_values)）；
      3. 调用 build_rigid_transform_matrix() + 矩阵乘法变换到 world_ros；
      4. 累积点云，定时发布地图。

    所有 topic 名称从 ROS 参数服务器读取（config.yaml 注入），
    与 settings.json drone_1 / front_center 配置严格对应。
    """

    def __init__(self):
        rospy.init_node("mountain_scanner_node")

        # ---------- 参数（对应 config.yaml）----------
        self.max_depth       = rospy.get_param("~max_depth",       10.0)
        self.min_depth       = rospy.get_param("~min_depth",        0.3)
        self.downsample_step = rospy.get_param("~downsample_step",    3)
        self.voxel_size      = rospy.get_param("~voxel_size",       0.1)
        self.max_points      = rospy.get_param("~max_points",   500000)

        # Topic（与 settings.json: drone_1 / front_center / DepthPlanner 严格一致）
        depth_topic       = rospy.get_param(
            "~depth_topic",       "/airsim_node/drone_1/front_center/DepthPlanner")
        camera_info_topic = rospy.get_param(
            "~camera_info_topic", "/airsim_node/drone_1/front_center/DepthPlanner/camera_info")
        odom_topic        = rospy.get_param(
            "~odom_topic",        "/airsim_node/drone_1/odom_local_ros")
        output_topic      = rospy.get_param(
            "~output_pointcloud", "/scanner/full_scene")

        # ---------- 全局累积点云 ----------
        self.all_points = np.empty((0, 3), dtype=np.float64)

        # ---------- 工具对象 ----------
        self.bridge       = CvBridge()
        self.tf_buffer    = tf2_ros.Buffer()
        self.tf_listener  = tf2_ros.TransformListener(self.tf_buffer)

        # 反投影函数：内参或分辨率变化时由 build_camera_projector() 重新生成
        # 类比 test2.py 中每次重新调用 fit_7th_order_polynomial 得到新的 poly 对象
        self._backproject     = None
        self._last_K          = None
        self._last_img_size   = None
        self._frame_id_logged = False

        # ---------- 订阅 ----------
        # depth_topic        — DepthPlanner 深度图 (settings.json ImageType=1, 32FC1)
        # camera_info_topic  — 对应相机内参（fx, fy, cx, cy 在 K 字段）
        # odom_topic         — 里程计；本节点不直接读位姿，用于时间对齐辅助 TF 一致性
        self.depth_sub = Subscriber(depth_topic,       Image)
        self.info_sub  = Subscriber(camera_info_topic, CameraInfo)
        self.odom_sub  = Subscriber(odom_topic,        Odometry)

        sync = ApproximateTimeSynchronizer(
            [self.depth_sub, self.info_sub, self.odom_sub], 10, 0.1
        )
        sync.registerCallback(self.process_and_accumulate)

        self.scene_pub     = rospy.Publisher(output_topic, PointCloud2, queue_size=1)
        self.publish_timer = rospy.Timer(rospy.Duration(2.0), self.publish_full_map)

        rospy.loginfo(
            f"山体扫描模式已启动！\n"
            f"  深度 topic : {depth_topic}\n"
            f"  内参 topic : {camera_info_topic}\n"
            f"  里程计     : {odom_topic}\n"
            f"  输出 topic : {output_topic}"
        )

    # ----------------------------------------------------------
    def _rebuild_projector_if_needed(self, info_msg, img_h, img_w):
        """
        内参或分辨率变化时，重新调用 build_camera_projector() 生成反投影函数。
        类比 test2.py 中输入参数改变时重新调用 fit_7th_order_polynomial() 得到新的 poly。
        """
        K_flat   = list(info_msg.K)
        img_size = (img_h, img_w)
        if K_flat == self._last_K and img_size == self._last_img_size:
            return   # 输入未变，复用已有反投影函数（类比 poly 对象不变时直接复用）

        # 从 CameraInfo.K 提取 [fx, fy, cx, cy]
        # K 以行优先存储：[fx, 0, cx,  0, fy, cy,  0, 0, 1]
        camera_intrinsics = [info_msg.K[0],   # fx
                             info_msg.K[4],   # fy
                             info_msg.K[2],   # cx
                             info_msg.K[5]]   # cy

        image_shape = [img_h, img_w]
        depth_range = [self.min_depth, self.max_depth]

        # 调用 build_camera_projector（类比调用 fit_7th_order_polynomial）
        self._backproject   = build_camera_projector(
            camera_intrinsics, image_shape, depth_range, self.downsample_step
        )
        self._last_K        = K_flat
        self._last_img_size = img_size

        fx, fy, cx, cy = camera_intrinsics
        rospy.loginfo(
            f"反投影函数已重建：fx={fx:.1f} fy={fy:.1f} cx={cx:.1f} cy={cy:.1f}，"
            f"图像 {img_w}×{img_h}，step={self.downsample_step}，"
            f"格网 {img_w // self.downsample_step}×{img_h // self.downsample_step}，"
            f"深度 [{self.min_depth}, {self.max_depth}] m"
        )

    # ----------------------------------------------------------
    def process_and_accumulate(self, depth_msg, info_msg, odom_msg):
        """
        同步回调（参数顺序与 ApproximateTimeSynchronizer 注册顺序一致）。
        odom_msg 仅参与时间对齐，坐标变换全部由 TF lookup_transform 完成。
        """
        try:
            cv_depth = self.bridge.imgmsg_to_cv2(depth_msg, "32FC1")
            img_h, img_w = cv_depth.shape

            # 1. 必要时重建反投影函数（类比 test2.py 重新 fit）
            self._rebuild_projector_if_needed(info_msg, img_h, img_w)
            if self._backproject is None:
                return

            # 首帧诊断：打印 frame_id，供验证 TF 树帧名
            if not self._frame_id_logged:
                rospy.loginfo(
                    f"[诊断] depth frame_id='{depth_msg.header.frame_id}'"
                    f" → TF 查询: world_ros ← {depth_msg.header.frame_id}"
                )
                self._frame_id_logged = True

            # 2. 调用反投影函数（类比 test2.py 中 poly(t_values)）
            points_cam = self._backproject(cv_depth)
            if points_cam is None:
                return

            # 3. 查询 TF：相机光学帧 → world_ros
            try:
                trans = self.tf_buffer.lookup_transform(
                    "world_ros",
                    depth_msg.header.frame_id,
                    depth_msg.header.stamp,
                    rospy.Duration(0.1),
                )

                # 4. 构建 4×4 变换矩阵（类比 test2.py 构造 A 矩阵后再操作）
                T = build_rigid_transform_matrix(
                    translation=[trans.transform.translation.x,
                                 trans.transform.translation.y,
                                 trans.transform.translation.z],
                    quaternion =[trans.transform.rotation.x,
                                 trans.transform.rotation.y,
                                 trans.transform.rotation.z,
                                 trans.transform.rotation.w],
                )

                # 5. 矩阵乘：相机系 → world_ros（类比 test2.py 用多项式对象求值）
                N     = len(points_cam)
                ones  = np.ones((N, 1), dtype=np.float64)
                pts_h = np.hstack([points_cam, ones])    # (N, 4)
                points_world = (T @ pts_h.T).T[:, :3]    # (N, 3)

                # 6. 累积全局点云
                self.all_points = np.vstack((self.all_points, points_world))

                # 7. 超限时体素滤波
                if len(self.all_points) > self.max_points:
                    self.all_points = self._voxel_filter(
                        self.all_points, self.voxel_size
                    )
                    rospy.loginfo(f"地图优化完成，保留点数: {len(self.all_points)}")

            except Exception as e:
                rospy.logwarn(f"TF 等待中... {e}")

        except Exception as e:
            rospy.logerr(f"处理错误: {e}")

    # ----------------------------------------------------------
    @staticmethod
    def _voxel_filter(points, size):
        """体素哈希下采样：每格保留一个代表点。"""
        keys = (points / size).astype(int)
        _, indices = np.unique(keys, axis=0, return_index=True)
        return points[indices]

    # ----------------------------------------------------------
    def publish_full_map(self, event):
        """定时发布：sensor_msgs/PointCloud2，坐标系 world_ros，字段 x y z（float32）。"""
        if len(self.all_points) == 0:
            return
        header = Header(frame_id="world_ros", stamp=rospy.Time.now())
        msg    = point_cloud2.create_cloud_xyz32(
            header, self.all_points.astype(np.float32)
        )
        self.scene_pub.publish(msg)
        rospy.loginfo(f"已更新全局场景，总点数: {len(self.all_points)}")


# ===========================================================
if __name__ == "__main__":
    scanner = StaticSceneScanner()
    rospy.spin()
