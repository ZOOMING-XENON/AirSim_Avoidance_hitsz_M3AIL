#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
ROS-only depth reconstruction node.

Inputs:
- depth image topic
- camera_info topic
- odom topic

Outputs:
- PointCloud2 topic for Foxglove/RViz

Key guarantees:
1) Depth, camera_info, odom are time-checked per callback.
2) Intrinsics + resolution consistency checks are enforced.
3) Supports raw/fused publish mode for debugging and stability.
"""

# ============================================================
# 导入标准库
# ============================================================
import ast             # 用于解析字符串形式的列表/元组
import math            # 数学运算
import struct          # 用于打包/解包二进制数据（RGB颜色转换）
from typing import Dict, Optional, Tuple  # 类型注解

# ============================================================
# 导入ROS库
# ============================================================
import message_filters                    # 消息时间同步过滤器
import numpy as np                         # 数值计算
import rospy                              # ROS Python接口
import sensor_msgs.point_cloud2 as pc2    # 点云消息处理
from nav_msgs.msg import Odometry         # 里程计消息
from sensor_msgs.msg import (
    CameraInfo,   # 相机内参（焦距、主点等）
    Image,        # 图像消息
    PointCloud2,  # 点云消息
    PointField,   # 点云字段定义
)
from std_msgs.msg import Header  # 消息头（时间戳、坐标系）


# ============================================================
# 工具函数：四元数转旋转矩阵
# ============================================================
def quaternion_to_rotation_matrix_wxyz(q: np.ndarray) -> np.ndarray:
    """
    将四元数[w, x, y, z]转换为3x3旋转矩阵

    四元数定义：
    - w: 实部（标量）
    - x, y, z: 虚部（向量）

    旋转矩阵公式（从四元数构建）：
    R = [
        [1-2(y²+z²),   2(xy-zw),     2(xz+yw)    ],
        [2(xy+zw),     1-2(x²+z²),   2(yz-xw)    ],
        [2(xz-yw),     2(yz+xw),     1-2(x²+y²)  ]
    ]

    参数:
        q: 四元数数组 [w, x, y, z]

    返回:
        3x3 旋转矩阵 (numpy数组)
    """
    q = np.asarray(q, dtype=np.float64).reshape(4)  # 确保是4元素数组
    w, x, y, z = q  # 解包四元数分量

    # 计算四元数模长并归一化（确保是单位四元数）
    n = np.linalg.norm([w, x, y, z])
    if n < 1e-12:  # 零四元数检查（避免除零）
        return np.eye(3, dtype=np.float64)  # 返回单位矩阵

    w, x, y, z = w / n, x / n, y / n, z / n  # 归一化

    # 标准四元数转旋转矩阵公式
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


# ============================================================
# 工具函数：欧拉角(度)转旋转矩阵
# ============================================================
def rpy_deg_to_rotation_matrix(rpy_deg: np.ndarray) -> np.ndarray:
    """
    将欧拉角 [roll, pitch, yaw]（角度制）转换为3x3旋转矩阵

    航空惯例的旋转顺序：Z轴(yaw) → Y轴(pitch) → X轴(roll)
    这是标准的"航空顺序"，不同于通常的XYZ顺序

    参数:
        rpy_deg: 欧拉角数组 [roll度, pitch度, yaw度]

    返回:
        3x3 旋转矩阵 (numpy数组)
    """
    # 将角度转换为弧度
    roll, pitch, yaw = np.deg2rad(np.asarray(rpy_deg, dtype=np.float64).reshape(3))

    # 预计算三角函数（减少重复计算）
    cr, sr = math.cos(roll), math.sin(roll)   # roll的余弦/正弦
    cp, sp = math.cos(pitch), math.sin(pitch) # pitch的余弦/正弦
    cy, sy = math.cos(yaw), math.sin(yaw)     # yaw的余弦/正弦

    # 绕X轴旋转矩阵 (roll)
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]], dtype=np.float64)
    # 绕Y轴旋转矩阵 (pitch)
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]], dtype=np.float64)
    # 绕Z轴旋转矩阵 (yaw)
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]], dtype=np.float64)

    # 应用旋转顺序：先roll，再pitch，最后yaw
    # 注意：矩阵乘法顺序与旋转顺序相反（最后应用的旋转在最左边）
    return rz @ ry @ rx


# ============================================================
# 主类：ROS深度图像点云重建节点
# ============================================================
class ROSDepthReconstructNode:
    # 坐标系转换矩阵：NED → ROS
    # AirSim使用NED坐标系（X前，Y右，Z下）
    # ROS使用ENU坐标系（X前，Y左，Z上）
    # 转换：对Y和Z轴取反
    _NED_TO_ROS = np.diag([1.0, -1.0, -1.0]).astype(np.float64)

    # --------------------------------------------------------
    # 静态方法：解析ROS参数中的3维向量
    # --------------------------------------------------------
    @staticmethod
    def _parse_vec3_param(name: str, default):
        """
        解析ROS参数中的3维向量，支持多种输入格式

        支持的格式：
        1. 列表/元组/numpy数组: [1.0, 2.0, 3.0]
        2. 字符串: "[1.0, 2.0, 3.0]" 或 "1.0, 2.0, 3.0"
        3. ROS launch替换（未解析时使用默认值）

        参数:
            name: 参数名称（用于错误消息）
            default: 默认值

        返回:
            numpy数组 (3,)
        """
        raw = rospy.get_param(name, default)  # 从ROS参数服务器获取

        # 格式1: 列表/元组/数组
        if isinstance(raw, (list, tuple, np.ndarray)):
            arr = np.asarray(raw, dtype=np.float64).reshape(-1)
            if arr.size != 3:
                raise ValueError(f"{name} must have 3 elements, got {arr.size}")
            return arr

        # 格式2: 字符串
        if isinstance(raw, str):
            text = raw.strip()
            # 检查ROS launch替换语法 $(env VAR) 或 $(arg VAR)
            if "$()" in text:
                rospy.logwarn(
                    "%s contains unresolved launch substitution '%s', fallback to default %s",
                    name,
                    text,
                    default,
                )
                return np.asarray(default, dtype=np.float64).reshape(3)

            # 尝试ast.literal_eval解析（如"[1.0, 2.0, 3.0]"）
            try:
                parsed = ast.literal_eval(text)
                arr = np.asarray(parsed, dtype=np.float64).reshape(-1)
                if arr.size != 3:
                    raise ValueError
                return arr
            except Exception:
                # 回退：解析逗号分隔的字符串 "1.0, 2.0, 3.0"
                parts = [
                    p.strip()
                    for p in text.replace("[", "").replace("]", "").split(",")
                    if p.strip()  # 过滤空字符串
                ]
                if len(parts) == 3:
                    return np.asarray(
                        [float(parts[0]), float(parts[1]), float(parts[2])],
                        dtype=np.float64,
                    )
                raise ValueError(f"Cannot parse {name}='{raw}'. Use [x, y, z].")

        raise ValueError(f"Unsupported type for {name}: {type(raw)}. Use [x, y, z].")

    # --------------------------------------------------------
    # 初始化方法
    # --------------------------------------------------------
    def __init__(self):
        """初始化节点：加载参数、创建订阅者/发布者、设置时间同步"""

        # ================== 输入话题配置 ==================
        self.depth_topic = rospy.get_param(
            "~depth_topic", "/airsim_node/drone_1/front_center/DepthPlanner"
        )
        self.camera_info_topic = rospy.get_param(
            "~camera_info_topic", self.depth_topic + "/camera_info"  # 自动添加camera_info后缀
        )
        self.odom_topic = rospy.get_param(
            "~odom_topic", "/airsim_node/drone_1/odom_local_ros"
        )

        # ================== 输出话题配置 ==================
        self.publish_topic = rospy.get_param(
            "~publish_topic", "/reconstruction/pointcloud"
        )
        if not self.publish_topic:  # 空字符串检查
            self.publish_topic = "/reconstruction/pointcloud"

        self.frame_id = rospy.get_param("~frame_id", "map")
        if not self.frame_id:
            self.frame_id = "map"

        # latch=True: 最后一条消息会被保存，新订阅者会立即收到
        self.publish_latch = bool(rospy.get_param("~publish_latch", False))

        # ================== 重建参数 ==================
        # 每隔N帧发布一次（减少计算负载）
        self.publish_every_n_frames = max(
            1, int(rospy.get_param("~publish_every_n_frames", 1))
        )
        # 深度有效范围（过滤极端值）
        self.depth_min = float(rospy.get_param("~depth_min", 0.2))
        self.depth_max = float(rospy.get_param("~depth_max", 80.0))
        # 像素采样步长（降采样，减少点数）
        self.pixel_stride = max(1, int(rospy.get_param("~pixel_stride", 4)))
        # 体素融合网格大小（单位：米）
        self.voxel_size = float(rospy.get_param("~voxel_size", 0.15))
        # 深度值缩放因子（如AirSim可能返回毫米）
        self.depth_scale = float(rospy.get_param("~depth_scale", 1.0))
        # 标记为无效的深度值（如65535表示无深度）
        self.invalid_depth = float(rospy.get_param("~invalid_depth", 65535.0))
        # 是否发布RGB颜色（否则点为白色）
        self.publish_rgb = bool(rospy.get_param("~publish_rgb", False))

        # ================== 发布模式 ==================
        # "fused": 融合多帧点云（体素平均）
        # "raw": 仅发布当前帧点云
        self.publish_mode = str(rospy.get_param("~publish_mode", "fused")).strip().lower()
        if self.publish_mode not in ("fused", "raw"):
            rospy.logwarn("Invalid publish_mode='%s', fallback to 'fused'", self.publish_mode)
            self.publish_mode = "fused"
        if self.publish_mode == "raw":
            rospy.logwarn(
                "[ros_depth_reconstruct] publish_mode=raw only outputs single-frame cloud. "
                "Use publish_mode=fused for multi-frame reconstruction."
            )
        # 当fused模式为空时，是否回退到raw模式
        self.publish_raw_when_fused_empty = bool(
            rospy.get_param("~publish_raw_when_fused_empty", True)
        )
        # 发布点数的最大限制（防止过大点云）
        self.max_publish_points = int(rospy.get_param("~max_publish_points", 80000))

        # ================== 姿态类型 ==================
        # "c2w": camera-to-world，直接使用里程计位姿
        # "w2c": world-to-camera，使用里程计的逆变换
        self.pose_type = rospy.get_param("~pose_type", "c2w")
        # 世界坐标反射（用于坐标系修正）
        self.world_reflect = rospy.get_param(
            "~world_reflect", "none"
        )  # none | flip_x | flip_y | flip_z
        # 最终镜像轴
        self.final_mirror_axis = rospy.get_param(
            "~final_mirror_axis", "none"
        )  # none | x | y | z

        # ================== 相机外参（相机在机体系中的位姿）==================
        # 相机在机体系中的位置偏移 [x, y, z] (单位：米)
        # 默认值 [0.46, 0.0, 0.0] 表示相机在无人机前方0.46米
        raw_camera_extrinsic_xyz = self._parse_vec3_param(
            "~camera_extrinsic_xyz", [0.46, 0.0, 0.0]
        )
        # 相机在机体系中的旋转 [roll, pitch, yaw] (单位：度)
        # 默认值 [0.0, 15.0, 0.0] 表示相机向下倾斜15度， 这个在settings里面可以查看
        raw_camera_extrinsic_rpy_deg = self._parse_vec3_param(
            "~camera_extrinsic_rpy_deg", [0.0, 15.0, 0.0]
        )
        # 相机外参的坐标系约定
        self.camera_extrinsic_convention = str(
            rospy.get_param("~camera_extrinsic_convention", "airsim_ned")
        ).strip().lower()
        if self.camera_extrinsic_convention not in ("airsim_ned", "ros"):
            rospy.logwarn(
                "Invalid camera_extrinsic_convention='%s', fallback to 'airsim_ned'",
                self.camera_extrinsic_convention,
            )
            self.camera_extrinsic_convention = "airsim_ned"

        # 计算相机外参的旋转矩阵
        raw_r_body_cam = rpy_deg_to_rotation_matrix(raw_camera_extrinsic_rpy_deg)
        # 根据坐标系约定进行转换
        if self.camera_extrinsic_convention == "airsim_ned":
            # AirSim使用NED坐标系，需要转换为ROS坐标系
            n = self._NED_TO_ROS
            self.camera_extrinsic_xyz = (n @ raw_camera_extrinsic_xyz).astype(np.float64)
            self.r_body_cam = (n @ raw_r_body_cam @ n.T).astype(np.float64)
        else:
            # 已经是ROS坐标系
            self.camera_extrinsic_xyz = raw_camera_extrinsic_xyz.astype(np.float64)
            self.r_body_cam = raw_r_body_cam.astype(np.float64)

        # ================== 内参一致性检查 ==================
        # 期望的相机内参（设为负值表示不检查）
        self.expected_width = int(rospy.get_param("~expected_width", -1))
        self.expected_height = int(rospy.get_param("~expected_height", -1))
        self.expected_fx = float(rospy.get_param("~expected_fx", -1.0))
        self.expected_fy = float(rospy.get_param("~expected_fy", -1.0))
        self.expected_cx = float(rospy.get_param("~expected_cx", -1.0))
        self.expected_cy = float(rospy.get_param("~expected_cy", -1.0))
        # 允许的内参误差
        self.intrinsics_tolerance = float(rospy.get_param("~intrinsics_tolerance", 1e-3))

        # ================== 时间同步配置 ==================
        # 同步队列大小（消息缓冲数量）
        self.sync_queue_size = int(rospy.get_param("~sync_queue_size", 30))
        # 时间模糊窗口（秒）：允许消息时间有差异
        self.sync_slop_sec = float(rospy.get_param("~sync_slop_sec", 0.05))
        # 时间同步容差（秒）：超过此值丢弃消息
        self.sync_tolerance_sec = float(rospy.get_param("~sync_tolerance_sec", 0.10))

        # ================== 创建发布者 ==================
        self.cloud_pub = rospy.Publisher(
            self.publish_topic,
            PointCloud2,
            queue_size=2,  # 队列大小
            latch=self.publish_latch,  # 是否锁定发布
        )

        # ================== 状态变量 ==================
        # 基准内参（用于运行时一致性检查）
        self.base_width: Optional[int] = None
        self.base_height: Optional[int] = None
        self.base_intrinsics: Optional[Tuple[float, float, float, float]] = None  # (fx, fy, cx, cy)

        # 体素融合累加器：key=(vx, vy, vz), value=[位置累加和, 颜色累加和, 点数]
        self.fusion_accum: Dict[Tuple[int, int, int], list] = {}
        # 统计计数器
        self.valid_frame_count = 0       # 有效帧数
        self.published_count = 0         # 已发布次数
        self.drop_sync_count = 0         # 因时间同步丢弃数
        self.drop_empty_frame_count = 0  # 因单帧空丢弃数
        self.drop_empty_fused_count = 0  # 因融合空丢弃数
        self.last_stamp = rospy.Time.now()  # 最后时间戳

        # ================== 创建订阅者和同步器 ==================
        # 订阅深度图像话题
        self.depth_sub = message_filters.Subscriber(self.depth_topic, Image)
        # 订阅相机内参话题
        self.info_sub = message_filters.Subscriber(self.camera_info_topic, CameraInfo)
        # 订阅里程计话题
        self.odom_sub = message_filters.Subscriber(self.odom_topic, Odometry)
        # 创建近似时间同步器
        self.sync = message_filters.ApproximateTimeSynchronizer(
            [self.depth_sub, self.info_sub, self.odom_sub],
            queue_size=self.sync_queue_size,
            slop=self.sync_slop_sec,
        )
        # 注册同步回调函数
        self.sync.registerCallback(self.synced_callback)

        # ================== 日志输出 ==================
        rospy.loginfo(
            "[ros_depth_reconstruct] sub depth=%s camera_info=%s odom=%s pub=%s mode=%s",
            self.depth_topic,
            self.camera_info_topic,
            self.odom_topic,
            self.publish_topic,
            self.publish_mode,
        )
        rospy.loginfo(
            "[ros_depth_reconstruct] camera_extrinsic convention=%s xyz=[%.4f %.4f %.4f]",
            self.camera_extrinsic_convention,
            self.camera_extrinsic_xyz[0],
            self.camera_extrinsic_xyz[1],
            self.camera_extrinsic_xyz[2],
        )

    # --------------------------------------------------------
    # 方法：检查期望的内参
    # --------------------------------------------------------
    def _assert_expected_intrinsics(
        self, width: int, height: int, fx: float, fy: float, cx: float, cy: float
    ) -> None:
        """
        检查当前内参是否与期望内参匹配

        参数:
            width: 图像宽度
            height: 图像高度
            fx, fy: 焦距
            cx, cy: 主点坐标

        异常:
            RuntimeError: 内参不匹配
        """
        tol = self.intrinsics_tolerance  # 允许的误差

        def fail(msg: str):
            rospy.logerr(msg)
            raise RuntimeError(msg)

        # 检查分辨率
        if self.expected_width > 0 and width != self.expected_width:
            fail(f"Width mismatch: current={width} expected={self.expected_width}")
        if self.expected_height > 0 and height != self.expected_height:
            fail(f"Height mismatch: current={height} expected={self.expected_height}")
        # 检查焦距
        if self.expected_fx > 0 and abs(fx - self.expected_fx) > tol:
            fail(f"fx mismatch: current={fx:.6f} expected={self.expected_fx:.6f}")
        if self.expected_fy > 0 and abs(fy - self.expected_fy) > tol:
            fail(f"fy mismatch: current={fy:.6f} expected={self.expected_fy:.6f}")
        # 检查主点
        if self.expected_cx > 0 and abs(cx - self.expected_cx) > tol:
            fail(f"cx mismatch: current={cx:.6f} expected={self.expected_cx:.6f}")
        if self.expected_cy > 0 and abs(cy - self.expected_cy) > tol:
            fail(f"cy mismatch: current={cy:.6f} expected={self.expected_cy:.6f}")

    # --------------------------------------------------------
    # 方法：运行时一致性检查
    # --------------------------------------------------------
    def _assert_runtime_consistency(
        self, width: int, height: int, fx: float, fy: float, cx: float, cy: float
    ) -> None:
        """
        检查运行时分辨率和内参是否保持一致

        第一次调用时设置基准值，之后每次检查是否与基准匹配
        同时调用 _assert_expected_intrinsics 检查期望值

        参数:
            width: 图像宽度
            height: 图像高度
            fx, fy: 焦距
            cx, cy: 主点坐标
        """
        # 首次调用：设置基准
        if self.base_width is None:
            self.base_width = width
            self.base_height = height
            self.base_intrinsics = (fx, fy, cx, cy)
            rospy.loginfo(
                "[ros_depth_reconstruct] baseline intrinsics: w=%d h=%d fx=%.6f fy=%.6f cx=%.6f cy=%.6f",
                width,
                height,
                fx,
                fy,
                cx,
                cy,
            )
            # 检查是否匹配期望值
            self._assert_expected_intrinsics(width, height, fx, fy, cx, cy)
            return

        # 检查分辨率变化
        if width != self.base_width or height != self.base_height:
            raise RuntimeError(
                f"Runtime resolution changed: ({width},{height}) != ({self.base_width},{self.base_height})"
            )

        # 检查内参变化
        bfx, bfy, bcx, bcy = self.base_intrinsics
        tol = self.intrinsics_tolerance
        if (
            abs(fx - bfx) > tol
            or abs(fy - bfy) > tol
            or abs(cx - bcx) > tol
            or abs(cy - bcy) > tol
        ):
            raise RuntimeError(
                "Runtime intrinsics changed beyond tolerance. "
                f"current=({fx:.6f},{fy:.6f},{cx:.6f},{cy:.6f}) "
                f"baseline=({bfx:.6f},{bfy:.6f},{bcx:.6f},{bcy:.6f})"
            )

    # --------------------------------------------------------
    # 方法：解码深度图像消息
    # --------------------------------------------------------
    def _decode_depth_msg(self, depth_msg: Image) -> np.ndarray:
        """
        将ROS Image消息解码为numpy数组

        支持的编码格式：
        - 32fc1: 32位浮点，单通道（单位：米）
        - 16uc1: 16位无符号字符，单通道
        - mono16: 16位单色图像

        参数:
            depth_msg: ROS Image消息

        返回:
            numpy数组，float32类型，shape=(height, width)
        """
        h = int(depth_msg.height)  # 图像高度
        w = int(depth_msg.width)   # 图像宽度
        enc = depth_msg.encoding.lower()  # 编码格式（小写）

        # 根据编码确定数据类型
        if enc == "32fc1":
            dtype = np.float32  # 32位浮点
        elif enc in ("16uc1", "mono16"):
            dtype = np.uint16  # 16位无符号整型
        else:
            raise RuntimeError(f"Unsupported depth encoding: {depth_msg.encoding}")

        # 计算期望的行字节数
        itemsize = np.dtype(dtype).itemsize
        expected_step = w * itemsize
        if depth_msg.step < expected_step:
            raise RuntimeError(
                f"Invalid depth step: step={depth_msg.step}, expected>={expected_step}"
            )

        # 将字节数据转换为numpy数组
        # 使用stride确保正确处理行对齐（可能有填充字节）
        arr = np.frombuffer(depth_msg.data, dtype=np.uint8)
        depth_2d = np.ndarray(
            shape=(h, w),
            dtype=dtype,
            buffer=arr,
            strides=(depth_msg.step, itemsize),
        ).copy()  # copy() 确保数据连续可用
        return depth_2d.astype(np.float32)  # 统一转换为float32

    # --------------------------------------------------------
    # 方法：从里程计消息提取位姿
    # --------------------------------------------------------
    def _pose_from_odom(self, odom_msg: Odometry) -> Tuple[np.ndarray, np.ndarray]:
        """
        从Odometry消息提取旋转矩阵和平移向量

        参数:
            odom_msg: ROS Odometry消息

        返回:
            (旋转矩阵, 平移向量)
            - 旋转矩阵: 3x3 numpy数组
            - 平移向量: (3,) numpy数组
        """
        # 提取位置
        p = odom_msg.pose.pose.position
        q = odom_msg.pose.pose.orientation
        t = np.array([p.x, p.y, p.z], dtype=np.float64)
        quat = np.array([q.w, q.x, q.y, q.z], dtype=np.float64)  # [w, x, y, z]
        r = quaternion_to_rotation_matrix_wxyz(quat)  # 四元数转旋转矩阵

        # 根据pose_type决定输出
        if self.pose_type == "w2c":
            # world-to-camera: 计算里程计的逆变换
            # T_wc = T_wb * T_bc = T_wb * inv(T_cb)
            t4 = np.eye(4, dtype=np.float64)
            t4[:3, :3] = r
            t4[:3, 3] = t
            t4 = np.linalg.inv(t4)  # 求逆变换
            return t4[:3, :3], t4[:3, 3]

        # camera-to-world: 直接返回
        return r, t

    # --------------------------------------------------------
    # 方法：深度图像投影到3D点云（核心算法）
    # --------------------------------------------------------
    def _project_points(
        self,
        depth_img: np.ndarray,
        fx: float,
        fy: float,
        cx: float,
        cy: float,
        r_wb: np.ndarray,
        t_wb: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        将深度图像投影到世界坐标系的3D点云

        投影流程：
        1. 采样像素网格（根据pixel_stride降采样）
        2. 深度有效性检验
        3. 针孔相机模型投影到相机坐标系
        4. 应用相机外参变换到机体系
        5. 应用里程计位姿变换到世界坐标系
        6. 应用世界坐标反射调整

        参数:
            depth_img: 深度图像 (H, W)
            fx, fy: 焦距
            cx, cy: 主点坐标
            r_wb: 世界到机体旋转矩阵
            t_wb: 世界到机体平移向量

        返回:
            (points, colors)
            - points: (N, 3) float32数组，3D坐标
            - colors: (N, 3) uint8数组，RGB颜色
        """
        h, w = depth_img.shape  # 图像尺寸
        stride = self.pixel_stride  # 采样步长

        # 生成像素坐标网格
        # yy: 行索引 (0, stride, 2*stride, ..., h-stride)
        # xx: 列索引 (0, stride, 2*stride, ..., w-stride)
        yy, xx = np.mgrid[0:h:stride, 0:w:stride]
        # 采样深度值
        d = depth_img[0:h:stride, 0:w:stride].astype(np.float64)
        # 应用深度缩放
        z = d * self.depth_scale

        # ================== 有效性检验 ==================
        # 1. 深度值是有限数
        valid = np.isfinite(z)
        # 2. 深度值在有效范围内
        valid &= (z >= self.depth_min) & (z <= self.depth_max)
        # 3. 深度值不是无效标记值（如65535）
        valid &= (d != self.invalid_depth)
        # 如果没有有效点，返回空数组
        if not np.any(valid):
            return np.empty((0, 3), dtype=np.float32), np.empty((0, 3), dtype=np.uint8)

        # ================== 相机坐标系投影 ==================
        # 注意：这里使用非标准投影（不同于OpenCV标准针孔模型）
        # 标准投影：X = (u-cx)*z/fx, Y = (v-cy)*z/fy, Z = z
        # 此处投影：X = z, Y = -(u-cx)*z/fx, Zc = -(v-cy)*z/fy
        # 这相当于相机坐标系旋转了90度（X轴指向深度）
        u = xx.astype(np.float64)  # 列索引
        v = yy.astype(np.float64)  # 行索引
        x = z  # 深度作为X坐标
        y = -(u - cx) * z / fx  # Y坐标（负号表示左手法则）
        zc = -(v - cy) * z / fy  # Z坐标

        # 组合为相机坐标系点 (N, 3)
        pts_cam = np.stack([x, y, zc], axis=-1).reshape(-1, 3)

        # ================== 坐标变换 ==================
        # 相机坐标系 → 机体系
        # pts_body = R_cb @ pts_cam^T + t_cb
        #           = R_cb @ pts_cam + t_cb
        # 等价于: pts_body = pts_cam @ R_cb^T + t_cb
        pts_body = pts_cam @ self.r_body_cam.T + self.camera_extrinsic_xyz

        # 机体系 → 世界坐标系
        # pts_world = R_wb @ pts_body + t_wb
        #          = pts_body @ R_wb^T + t_wb
        pts_world = pts_body @ r_wb.T + t_wb

        # ================== 世界坐标反射调整 ==================
        if self.world_reflect == "flip_x":
            pts_world[:, 0] *= -1.0  # X轴翻转
        elif self.world_reflect == "flip_y":
            pts_world[:, 1] *= -1.0  # Y轴翻转
        elif self.world_reflect == "flip_z":
            pts_world[:, 2] *= -1.0  # Z轴翻转
        elif self.world_reflect not in ("none", ""):
            rospy.logwarn_throttle(
                5.0,
                "Unknown world_reflect='%s' (use none/flip_x/flip_y/flip_z).",
                self.world_reflect,
            )

        # ================== 最终镜像 ==================
        if self.final_mirror_axis in ("x", "y", "z"):
            axis = {"x": 0, "y": 1, "z": 2}[self.final_mirror_axis]
            pts_world[:, axis] *= -1.0

        # ================== 过滤和颜色 ==================
        # 只保留有效点
        valid_flat = valid.reshape(-1)
        points = pts_world[valid_flat].astype(np.float32)
        # 颜色默认为白色 (255, 255, 255)
        colors = np.full((points.shape[0], 3), 255, dtype=np.uint8)
        return points, colors

    # --------------------------------------------------------
    # 方法：体素融合累加
    # --------------------------------------------------------
    def _accumulate_voxels(self, points: np.ndarray, colors: np.ndarray) -> None:
        """
        将新的点云累加到体素融合器中

        原理：
        1. 将每个点映射到体素网格（离散化）
        2. 对每个体素，累加位置和颜色
        3. 记录每个体素的点数

        参数:
            points: (N, 3) 点坐标
            colors: (N, 3) 颜色
        """
        if points.shape[0] == 0:  # 空点云检查
            return

        # 计算每个点的体素索引
        # floor(x/voxel_size) 将空间划分为voxel_size大小的立方体
        idx = np.floor(points / self.voxel_size).astype(np.int64)

        # 找出所有唯一的体素及其索引映射
        # uniq: (M, 3) 唯一体素坐标
        # inv: (N,) 每个点对应的唯一体素索引
        uniq, inv = np.unique(idx, axis=0, return_inverse=True)
        inv = np.asarray(inv, dtype=np.int64).reshape(-1)
        cnt = np.bincount(inv)  # 每个体素的点数

        # 计算每个体素的位置和颜色累加和
        sum_p = np.zeros((uniq.shape[0], 3), dtype=np.float64)
        sum_c = np.zeros((uniq.shape[0], 3), dtype=np.float64)
        for i in range(3):
            # bincount带权重累加
            sum_p[:, i] = np.bincount(inv, weights=points[:, i])
            sum_c[:, i] = np.bincount(inv, weights=colors[:, i])

        # 累加到融合累加器
        for k, voxel in enumerate(uniq):
            key = (int(voxel[0]), int(voxel[1]), int(voxel[2]))
            if key not in self.fusion_accum:
                # 新体素：初始化累加器
                self.fusion_accum[key] = [sum_p[k], sum_c[k], float(cnt[k])]
            else:
                # 已存在体素：累加
                self.fusion_accum[key][0] += sum_p[k]
                self.fusion_accum[key][1] += sum_c[k]
                self.fusion_accum[key][2] += float(cnt[k])

    # --------------------------------------------------------
    # 方法：完成体素融合
    # --------------------------------------------------------
    def _finalize_fusion(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        计算所有体素的平均值，完成融合

        对每个体素：
        - 平均位置 = 位置累加和 / 点数
        - 平均颜色 = 颜色累加和 / 点数

        返回:
            (points, colors)
            - points: (M, 3) 融合后的点坐标
            - colors: (M, 3) 融合后的颜色
        """
        n = len(self.fusion_accum)  # 体素数量
        points = np.zeros((n, 3), dtype=np.float32)
        colors = np.zeros((n, 3), dtype=np.uint8)

        # 遍历所有体素计算平均值
        for i, v in enumerate(self.fusion_accum.values()):
            p_sum, c_sum, cnt = v  # 解包累加器
            points[i] = (p_sum / cnt).astype(np.float32)
            colors[i] = np.clip(c_sum / cnt, 0, 255).astype(np.uint8)

        return points, colors

    # --------------------------------------------------------
    # 方法：限制发布点数
    # --------------------------------------------------------
    def _limit_points(
        self, points: np.ndarray, colors: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        如果点数超过限制，进行均匀降采样

        参数:
            points: (N, 3) 点坐标
            colors: (N, 3) 颜色

        返回:
            (points, colors) 降采样后
        """
        n = points.shape[0]
        # 检查是否需要降采样
        if self.max_publish_points <= 0 or n <= self.max_publish_points:
            return points, colors
        # 计算采样步长
        step = int(math.ceil(float(n) / float(self.max_publish_points)))
        return points[::step], colors[::step]

    # --------------------------------------------------------
    # 方法：构建点云消息
    # --------------------------------------------------------
    def _build_cloud_msg(
        self,
        points: np.ndarray,
        colors: np.ndarray,
        stamp: rospy.Time,
        frame_id: str,
    ) -> PointCloud2:
        """
        将点数组转换为ROS PointCloud2消息

        参数:
            points: (N, 3) 点坐标
            colors: (N, 3) RGB颜色
            stamp: 时间戳
            frame_id: 坐标系ID

        返回:
            PointCloud2消息
        """
        # 构建消息头
        header = Header()
        header.stamp = stamp
        header.frame_id = frame_id

        # 不带RGB：只包含xyz
        if not self.publish_rgb:
            return pc2.create_cloud_xyz32(header, points)

        # 带RGB：将三个字节打包成一个float32
        # RGB格式：R高字节(16-23), G中字节(8-15), B低字节(0-7)
        rgb_uint32 = (
            (colors[:, 0].astype(np.uint32) << 16)
            | (colors[:, 1].astype(np.uint32) << 8)
            | colors[:, 2].astype(np.uint32)
        )
        # 将uint32转换为float32（用于点云字段）
        rgb_float = np.array(
            [struct.unpack("f", struct.pack("I", int(v)))[0] for v in rgb_uint32],
            dtype=np.float32,
        )
        # 组合xyz和rgb
        payload = np.column_stack((points, rgb_float))

        # 定义点云字段
        fields = [
            PointField("x", 0, PointField.FLOAT32, 1),
            PointField("y", 4, PointField.FLOAT32, 1),
            PointField("z", 8, PointField.FLOAT32, 1),
            PointField("rgb", 12, PointField.FLOAT32, 1),
        ]
        return pc2.create_cloud(header, fields, payload)

    # --------------------------------------------------------
    # 方法：同步回调函数（主处理逻辑）
    # --------------------------------------------------------
    def synced_callback(
        self,
        depth_msg: Image,
        info_msg: CameraInfo,
        odom_msg: Odometry,
    ) -> None:
        """
        时间同步回调函数，处理深度图像并发布点云

        处理流程：
        1. 时间同步检查 → 丢弃不匹配的消息
        2. 解码深度图像
        3. 提取相机内参
        4. 运行时一致性检查
        5. 从里程计获取位姿
        6. 投影到3D点云
        7. 有效性检查 → 丢弃空点云
        8. 体素融合累加
        9. 发布决策（raw/fused）
        10. 点数限制
        11. 发布点云消息
        """
        try:
            # ================== 1. 时间同步检查 ==================
            # 计算时间差
            dt_info = abs((depth_msg.header.stamp - info_msg.header.stamp).to_sec())
            dt_odom = abs((depth_msg.header.stamp - odom_msg.header.stamp).to_sec())
            # 如果时间差超过容差，丢弃此消息
            if dt_info > self.sync_tolerance_sec or dt_odom > self.sync_tolerance_sec:
                self.drop_sync_count += 1
                rospy.logwarn_throttle(
                    1.0,
                    "Drop(sync): depth-info=%.6f depth-odom=%.6f tol=%.6f count=%d",
                    dt_info,
                    dt_odom,
                    self.sync_tolerance_sec,
                    self.drop_sync_count,
                )
                return

            # ================== 2. 解码深度图像 ==================
            depth_img = self._decode_depth_msg(depth_msg)
            h, w = depth_img.shape

            # ================== 3. 提取相机内参 ==================
            # 从CameraInfo的K矩阵提取内参
            fx, fy, cx, cy = (
                float(info_msg.K[0]),  # fx
                float(info_msg.K[4]),  # fy
                float(info_msg.K[2]),  # cx
                float(info_msg.K[5]),  # cy
            )

            # ================== 4. 相机信息一致性检查 ==================
            # 检查camera_info中的分辨率是否与实际匹配
            if info_msg.width > 0 and int(info_msg.width) != w:
                raise RuntimeError(
                    f"camera_info.width={info_msg.width} != depth.width={w}"
                )
            if info_msg.height > 0 and int(info_msg.height) != h:
                raise RuntimeError(
                    f"camera_info.height={info_msg.height} != depth.height={h}"
                )

            # 运行时一致性检查（分辨率和内参）
            self._assert_runtime_consistency(w, h, fx, fy, cx, cy)

            # ================== 5. 从里程计获取位姿 ==================
            r_wb, t_wb = self._pose_from_odom(odom_msg)

            # ================== 6. 投影到3D点云 ==================
            frame_points, frame_colors = self._project_points(
                depth_img, fx, fy, cx, cy, r_wb, t_wb
            )

            # ================== 7. 有效性检查 ==================
            if frame_points.shape[0] == 0:
                self.drop_empty_frame_count += 1
                rospy.logwarn_throttle(
                    1.0,
                    "Drop(empty frame): count=%d",
                    self.drop_empty_frame_count,
                )
                return

            # ================== 8. 体素融合累加 ==================
            self._accumulate_voxels(frame_points, frame_colors)
            self.valid_frame_count += 1
            self.last_stamp = depth_msg.header.stamp

            # ================== 9. 发布决策 ==================
            # 每隔N帧才发布一次
            if self.valid_frame_count % self.publish_every_n_frames != 0:
                return

            # raw模式：直接发布当前帧
            if self.publish_mode == "raw":
                pub_points, pub_colors = frame_points, frame_colors
            else:
                # fused模式：从融合累加器获取结果
                pub_points, pub_colors = self._finalize_fusion()
                # 如果融合结果为空
                if pub_points.shape[0] == 0:
                    self.drop_empty_fused_count += 1
                    if self.publish_raw_when_fused_empty:
                        # 回退到raw模式
                        pub_points, pub_colors = frame_points, frame_colors
                    else:
                        rospy.logwarn_throttle(
                            1.0,
                            "Drop(empty fused): count=%d",
                            self.drop_empty_fused_count,
                        )
                        return

            # ================== 10. 点数限制 ==================
            pub_points, pub_colors = self._limit_points(pub_points, pub_colors)
            if pub_points.shape[0] == 0:
                return

            # ================== 11. 发布点云 ==================
            msg = self._build_cloud_msg(pub_points, pub_colors, self.last_stamp, self.frame_id)
            self.cloud_pub.publish(msg)
            self.published_count += 1

            # ================== 日志输出 ==================
            pmin = np.min(pub_points, axis=0)  # 点云最小边界
            pmax = np.max(pub_points, axis=0)  # 点云最大边界
            rospy.loginfo_throttle(
                1.0,
                "[ros_depth_reconstruct] valid=%d pub=%d mode=%s pts=%d vox=%d topic=%s frame=%s bbox=[%.2f %.2f %.2f]-[%.2f %.2f %.2f] drops(sync=%d,empty_f=%d,empty_vox=%d)",
                self.valid_frame_count,
                self.published_count,
                self.publish_mode,
                pub_points.shape[0],
                len(self.fusion_accum),
                self.publish_topic,
                self.frame_id,
                pmin[0], pmin[1], pmin[2],
                pmax[0], pmax[1], pmax[2],
                self.drop_sync_count,
                self.drop_empty_frame_count,
                self.drop_empty_fused_count,
            )

        except Exception as exc:
            # 捕获所有异常，避免节点崩溃
            rospy.logerr("Reconstruction callback error: %s", str(exc))

    # --------------------------------------------------------
    # 方法：进入ROS spin循环
    # --------------------------------------------------------
    def spin(self):
        """进入ROS事件循环，等待回调"""
        rospy.spin()


# ============================================================
# 主函数入口
# ============================================================
def main():
    """节点主函数：初始化并启动节点"""
    rospy.init_node("airsim_depth_reconstruct_foxglove")  # 注册节点
    node = ROSDepthReconstructNode()  # 创建节点实例
    node.spin()  # 进入事件循环


if __name__ == "__main__":
    main()
