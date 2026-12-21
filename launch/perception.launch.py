"""RealSense カメラ（既定で同時起動）と YOLO 3D 認識ノードをまとめて起動する launch ファイル。

使用例:
  # 実機 RealSense カメラ + YOLO 3D ノードを一括起動（既定値: config/perception.yaml）
  ros2 launch realsense_perception perception.launch.py

  # rosbag 再生や Unity シミュレータと組み合わせるとき（カメラ起動なし）
  ros2 launch realsense_perception perception.launch.py use_camera:=false

  # CPU モードに切り替えるとき（既定は GPU モード、CUDA がなければ自動で CPU に切替）
  ros2 launch realsense_perception perception.launch.py use_cpu:=true

  # 信頼度やカメラ高さをその場だけ上書きするとき
  ros2 launch realsense_perception perception.launch.py conf_thresh:=0.50 camera_height_m:=0.50
"""

import os
import yaml

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    IncludeLaunchDescription,
    OpaqueFunction,
    PopLaunchConfigurations,
    PushLaunchConfigurations,
    ResetLaunchConfigurations,
)
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _build_actions(context):
    """YAML 設定と launch 引数を合成して起動アクションを生成する。"""
    share_dir = get_package_share_directory("realsense_perception")
    cfg_arg = LaunchConfiguration("config_file").perform(context).strip()
    cfg_path = cfg_arg or os.path.join(share_dir, "config", "perception.yaml")

    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    actions = []

    # use_camera が未指定のときは perception.yaml の realsense_camera.enable を採用
    rs_cfg = cfg["realsense_camera"]
    use_camera_arg = LaunchConfiguration("use_camera").perform(context).strip().lower()
    use_camera = (
        use_camera_arg == "true" if use_camera_arg else bool(rs_cfg.get("enable", True))
    )
    if use_camera:
        rs_share = get_package_share_directory("realsense2_camera")
        actions.extend(
            [
                # rs_launch.py の同名引数（config_file 等）との衝突・未対応引数警告を防ぐため一時退避
                PushLaunchConfigurations(),
                ResetLaunchConfigurations(),
                IncludeLaunchDescription(
                    PythonLaunchDescriptionSource(os.path.join(rs_share, "launch", "rs_launch.py")),
                    launch_arguments={
                        "rgb_camera.color_profile": str(rs_cfg["color_profile"]),
                        "depth_module.depth_profile": str(rs_cfg["depth_profile"]),
                        "align_depth.enable": str(rs_cfg["align_depth"]).lower(),
                        "enable_sync": str(rs_cfg["enable_sync"]).lower(),
                        "pointcloud.enable": str(rs_cfg["enable_pointcloud"]).lower(),
                    }.items(),
                ),
                PopLaunchConfigurations(),
            ]
        )

    # 明示指定された launch 引数のみノードパラメータとして上書き（未指定は YAML を使用）
    node_params = {"config_file": cfg_path}
    use_cpu_arg = LaunchConfiguration("use_cpu").perform(context).strip().lower()
    if use_cpu_arg in ("true", "1", "yes"):
        node_params["use_cpu"] = True
    elif use_cpu_arg in ("false", "0", "no"):
        node_params["use_cpu"] = False

    float_overrides = ["conf_thresh", "camera_height_m", "camera_pitch_deg"]
    int_overrides = ["imgsz"]
    str_overrides = ["device", "model_path"]

    for key in float_overrides:
        val = LaunchConfiguration(key).perform(context).strip()
        if val:
            node_params[key] = float(val)
    for key in int_overrides:
        val = LaunchConfiguration(key).perform(context).strip()
        if val:
            node_params[key] = int(val)
    for key in str_overrides:
        val = LaunchConfiguration(key).perform(context).strip()
        if val:
            node_params[key] = val

    actions.append(
        Node(
            package="realsense_perception",
            executable="yolo_3d_node",
            name=str(cfg["ros"]["node_name"]),
            output="screen",
            parameters=[node_params],
        )
    )
    return actions


def generate_launch_description():
    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "use_camera",
                default_value="",
                description="実機 RealSense 同時起動の上書き（true / false、未指定時は YAML 設定 = true）",
            ),
            DeclareLaunchArgument(
                "config_file",
                default_value="",
                description="perception.yaml のパス（未指定時はパッケージ既定の YAML）",
            ),
            DeclareLaunchArgument("model_path", default_value="", description="YOLO 重みファイルの上書きパス"),
            DeclareLaunchArgument("conf_thresh", default_value="", description="信頼度しきい値の上書き（例: 0.65）"),
            DeclareLaunchArgument(
                "use_cpu",
                default_value="",
                description="CPU モード切替（true=CPU / false=GPU、未指定時は YAML 設定 = false）",
            ),
            DeclareLaunchArgument(
                "imgsz",
                default_value="",
                description="推論解像度の上書き（未指定時は GPU=640 / CPU=416）",
            ),
            DeclareLaunchArgument(
                "device",
                default_value="",
                description="推論デバイス上書き（0 / auto / cpu、未指定時は YAML 設定 = 0）",
            ),
            DeclareLaunchArgument("camera_height_m", default_value="", description="固定カメラの床からの高さ [m]"),
            DeclareLaunchArgument("camera_pitch_deg", default_value="", description="固定カメラの下向き角度 [deg]"),
            OpaqueFunction(function=_build_actions),
        ]
    )
