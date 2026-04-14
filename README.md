# 最初版本
# 放在/mnt/c/Users/maofa/Desktop/Fzx_Areosim_reproducion/Aeroseek_Airsim_ROS-main的是我魔改过后的版本


## 📁 项目目录结构说明

本项目基于 ROS + AirSim 构建, 目录结构如下：

```
.
├── .vscode/                # VS Code 配置文件夹
├── build/                  # catkin 编译生成目录（自动生成，可忽略）
├── devel/                  # catkin 开发环境目录（自动生成，可忽略）
├── shfiles/                # 自定义脚本文件夹（如启动脚本、工具脚本）
├── src/                    # ROS 工作空间源码目录
│   ├── AirsimLib/          # AirSim 原始源码和依赖库
│   │   ├── AirLib/         # AirSim 核心飞行控制库
│   │   ├── cmake/          # CMake 配置模板和宏
│   │   ├── external/       # 第三方依赖库（rpc）
│   │   └── MavLinkCom/     # MAVLink 通信库
│   └── Simulator/          # 自定义 ROS 仿真模块合集
│       ├── airsim_ros_pkgs/   # ROS 封装的 AirSim 接口（话题/服务桥接）
│       ├── quadrotor_msgs/    # 自定义消息定义包（如 PositionCommand）
│       ├── uav_control/       # 控制器主程序（接收 odom、输出控制指令）
│       └── uav_utils/         # 控制与导航通用工具包（坐标转换、旋转变化等）
├── .catkin_workspace       # 标记 catkin workspace
├── .gitignore              # Git 忽略规则
└── README.md               # 项目说明文件（即本文件）
```

### 📌 补充说明

- 本项目基于 `catkin` 构建系统，所有 ROS 包放置于 `src/Simulator/` 中。
- `AirsimLib/` 是直接集成的 AirSim 源码，通常不修改，也不建议提交其编译产物。
- `quadrotor_msgs/` 中定义了如 `PositionCommand.msg` 的消息类型，用于控制数据通信。
- `uav_control/` 为主控制逻辑 ROS 包，包含控制节点与参数配置。
- `uav_utils/` 封装了控制/导航过程常用的数学工具与四元数等旋转矩阵函数。

### 使用教程

1. 本项目基于`Ubuntu20.04 WSL`，`ros-noetic`以及`Cosys-AirSim v3.3 for Unreal v5.5`构建。

2. 首先需要下载本仓库（建议下载到WSL目录下）
    ```
    git clone https://github.com/Gancenty/Aeroseek_Airsim_ROS.git
    ```

3. 安装`ros-noetic`，推荐使用fish ros一键安装
    ```
    wget http://fishros.com/install -O fishros && . fishros
    ```
    安装 mavros
    ```
    sudo apt-get install ros-noetic-mavros
    cd /opt/ros/noetic/lib/mavros
    sudo ./install_geographiclib_datasets.sh
    ```
    安装Foxglove，用于Windows可视化
    ```
    sudo apt install ros-$ROS_DISTRO-foxglove-bridge
    ```
    安装 pybind11_catkin
    ```
    sudo apt install ros-$ROS_DISTRO-pybind11-catkin
    ```
    安装 octomap
    ```
    sudo apt install ros-noetic-octomap-server
    ```
    新建conda环境
    ```
    conda create -n airsim python=3.10
    conda activate airsim
    conda install libffi==3.3
    pip install rospkg scipy ruamel.yaml safetensors opencv-python==4.11.0.86 opencv-contrib-python==4.11.0.86 empy==3.3.4 numpy==1.26.4 -i https://pypi.tuna.tsinghua.edu.cn/simple
    ```

4. 编译本项目
    ```
    catkin_make
    ```

5. 复制`src/Simulator/airsim_ros_pkgs/config/settings.json`到Windows的`~\Documents\AirSim`目录下。

    更改`src/Simulator/airsim_ros_pkgs/config/vehicle.yaml`中的相对应相机分辨率，
    
    更改`src/Simulator/airsim_ros_pkgs/launch/airsim_node.launch`中的`host`为Windows的ip地址，
    
    需要通过在WSL终端运行`ip route show | grep -i default | awk '{ print $3}'`查看，通常是`172.22.96.1` 
    
    注意UE5的防火墙允许公有访问。

5. 编译成功后测试与Airsim的连接，Windows启动Airsim，WSL运行以下命令，观察是否连接成功，
    ```
    source ./devel/setup.bash
    roslaunch airsim_ros_pkgs airsim_node.launch 
    ```
    成功后可以运行`rqt_image_view`查看深度图。

6. Airsim的控制话题（姿态控制或者角速度控制）为`/setpoint_raw/attitude`，如需控制器则需要运行以下命令（airsim_node默认启动）
    ```
    source ./devel/setup.bash
    roslaunch uav_control control_node.launch 
    ```
    该节点会订阅`/position_cmd`收到的PositionCommand信息，用于发布`/airsim_node/drone_1/setpoint_raw/attitude`话题到Airsim实现位置，速度，加速度和偏航角控制。

    测试文件在`src/Simulator/uav_control/scripts/main.py`。用于发布目标点。

7. 将Policy中的Aeroseek附加到PYTHONPATH中，注意`~/Aeroseek_Airsim_ROS/src/Policy`路径可能不一样在你的电脑上。
    ```
    export PYTHONPATH=$PYTHONPATH:~/Aeroseek_Airsim_ROS/src/Policy
    ```
    
### Issue

1. 使用conda的python运行cv_bridge相关代码时候报错`ImportError: /lib/x86_64-linux-gnu/libp11-kit.so.0: undefined symbol: ffi_type_pointer, version LIBFFI_BASE_7.0`解决方案
    ```
    conda install libffi==3.3
    ```

2. 避免每次都要`source ./devel/setup.bash`的方法，打开`~/.bashrc`文件，最后面加上这一段。
    ```
    if [ -f ./devel/setup.bash ]; then
        source ./devel/setup.bash
        echo 'ros source success'
    fi
    ```

3. 删除所有的__pycache__文件夹
    ```
    find . -type d -name "__pycache__" -exec rm -r {} +
    ```

4. 删除所有的Zone.Identifier文件
    ```
    find . -type f -name '*:Zone.Identifier' -delete
    ```