#!/usr/bin/env python3
"""RealSense + YOLO11 + 深度/床面投影ハイブリッド 3D 認識 ROS 2 ノード。

すべての既定値・しきい値は `config/perception.yaml` で管理します。
起動時の ROS パラメータで必要な項目だけ上書きできます（例: `conf_thresh:=0.65`）。
"""

from .venv_bootstrap import import_ultralytics_or_raise

# numpy / torch / rclpy の読み込み前に YOLO 用仮想環境（~/yolo_venv 等）を自動探索
YOLO = import_ultralytics_or_raise()

import json
import threading
import time
from dataclasses import replace

import cv2
import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CameraInfo, CompressedImage, Image
from std_msgs.msg import String
from visualization_msgs.msg import MarkerArray

from .config_loader import (
    load_perception_config,
    resolve_asset_path,
    resolve_inference_target,
)
from .estimator_3d import estimate_box_3d
from .floor_plane import fit_floor_plane_invz
from .image_codec import NS_PER_SEC, decode_color, decode_depth
from .visualizer import build_marker_array, draw_overlay


class RealSenseYolo3DNode(Node):
    """カラー・深度画像を受け取り、物体の 3D 位置と確認映像を配信するノード。"""

    def __init__(self):
        # 一時ノード名で立ち上げ、YAML 設定（config_file）を読み込んで適用
        super().__init__("realsense_yolo_3d")

        # 空文字・負値などの未指定値は YAML の値をそのまま使うためのセンチネル
        self.declare_parameter("config_file", "")
        cfg_file = str(self.get_parameter("config_file").value).strip()
        self.cfg = load_perception_config(cfg_file or None)

        self.declare_parameter("model_path", "")
        self.declare_parameter("color_topic", "")
        self.declare_parameter("depth_topic", "")
        self.declare_parameter("camera_info_topic", "")
        self.declare_parameter("conf_thresh", -1.0)
        self.declare_parameter("imgsz", -1)
        self.declare_parameter("use_cpu", self.cfg.model.use_cpu)
        self.declare_parameter("device", "")
        self.declare_parameter("camera_height_m", -1.0)
        self.declare_parameter("camera_pitch_deg", -999.0)
        self.declare_parameter("publish_debug", True)
        self.declare_parameter("qos_reliable", False)
        self.declare_parameter("use_qos_from_yaml", True)

        # CLI / launch 引数で明示された項目だけ YAML を上書き
        model_override = str(self.get_parameter("model_path").value).strip()
        model_path = resolve_asset_path(model_override) if model_override else self.cfg.model.weights_path

        conf_override = float(self.get_parameter("conf_thresh").value)
        self.conf_thresh = conf_override if conf_override >= 0.0 else self.cfg.model.conf_thresh

        use_cpu = bool(self.get_parameter("use_cpu").value)
        dev_override = str(self.get_parameter("device").value).strip()
        imgsz_override = int(self.get_parameter("imgsz").value)
        self.device, self.imgsz = resolve_inference_target(
            self.cfg.model,
            use_cpu=use_cpu,
            device_override=dev_override,
            imgsz_override=imgsz_override,
            logger=self.get_logger(),
        )

        height_override = float(self.get_parameter("camera_height_m").value)
        pitch_override = float(self.get_parameter("camera_pitch_deg").value)
        self.mount_cfg = replace(
            self.cfg.camera.fixed_mount,
            height_m=height_override if height_override >= 0.0 else self.cfg.camera.fixed_mount.height_m,
            pitch_deg=pitch_override if pitch_override > -900.0 else self.cfg.camera.fixed_mount.pitch_deg,
        )

        color_topic = str(self.get_parameter("color_topic").value).strip() or self.cfg.topics.color
        depth_topic = str(self.get_parameter("depth_topic").value).strip() or self.cfg.topics.depth
        info_topic = str(self.get_parameter("camera_info_topic").value).strip() or self.cfg.topics.camera_info

        self.publish_debug = bool(self.get_parameter("publish_debug").value)
        if bool(self.get_parameter("use_qos_from_yaml").value):
            qos_reliable = self.cfg.ros.qos_reliable
        else:
            qos_reliable = bool(self.get_parameter("qos_reliable").value)

        # YOLO モデルを読み込み、初回遅延を防ぐためウォームアップ推論を実施
        mode_label = "CPU" if self.device == "cpu" else f"GPU:{self.device}"
        self.get_logger().info(
            f"モデル読み込み中: {model_path} (mode={mode_label}, imgsz={self.imgsz}, conf={self.conf_thresh})"
        )
        self.model = YOLO(model_path)
        dummy = np.zeros((self.cfg.model.warmup_height, self.cfg.model.warmup_width, 3), dtype=np.uint8)
        self.model.predict(dummy, imgsz=self.imgsz, device=self.device, verbose=False)

        self._lock = threading.Lock()
        self._latest_depth = None
        self._cam_info = None
        self._last_fps = 0.0

        reliability = ReliabilityPolicy.RELIABLE if qos_reliable else ReliabilityPolicy.BEST_EFFORT
        sub_qos = QoSProfile(
            depth=self.cfg.ros.sub_queue_depth,
            reliability=reliability,
            history=HistoryPolicy.KEEP_LAST,
        )

        self.create_subscription(CameraInfo, info_topic, self._on_info, sub_qos)
        self.create_subscription(Image, depth_topic, self._on_depth, sub_qos)
        self.create_subscription(Image, color_topic, self._on_color, sub_qos)

        self.pub_json = self.create_publisher(String, self.cfg.topics.output_json, self.cfg.ros.pub_queue_depth)
        self.pub_markers = self.create_publisher(
            MarkerArray, self.cfg.topics.output_markers, self.cfg.ros.pub_queue_depth
        )
        self.pub_debug_raw = (
            self.create_publisher(
                Image, self.cfg.topics.output_debug_image_raw, self.cfg.ros.debug_queue_depth
            )
            if self.publish_debug
            else None
        )
        self.pub_debug = (
            self.create_publisher(
                CompressedImage, self.cfg.topics.output_debug_image, self.cfg.ros.debug_queue_depth
            )
            if self.publish_debug
            else None
        )

        mode = "固定カメラ床面投影" if self.mount_cfg.height_m > 0.0 else "自動緑床フィッティング"
        self.get_logger().info(
            f"準備完了 | color={color_topic}, depth={depth_topic}, "
            f"QoS={'RELIABLE' if qos_reliable else 'BEST_EFFORT'}, 床推定={mode}"
        )

    def _on_info(self, msg: CameraInfo):
        """カメラ内部パラメータ（fx, fy, cx, cy）と frame_id を保存する。"""
        with self._lock:
            self._cam_info = (
                float(msg.k[0]),
                float(msg.k[4]),
                float(msg.k[2]),
                float(msg.k[5]),
                msg.header.frame_id or self.cfg.ros.default_frame_id,
            )

    def _on_depth(self, msg: Image):
        """最新の Aligned Depth 画像（mm）をキャッシュする。"""
        try:
            dep = decode_depth(msg)
        except Exception as exc:
            self.get_logger().warn(f"深度画像のデコードに失敗しました: {exc}")
            return
        with self._lock:
            self._latest_depth = dep

    def _on_color(self, msg: Image):
        """カラー画像を受け取り、YOLO 推論 → 3D 推定 → トピック配信を実行する。"""
        t0 = time.perf_counter()
        try:
            bgr = decode_color(msg)
        except Exception as exc:
            self.get_logger().warn(f"カラー画像のデコードに失敗しました: {exc}")
            return

        with self._lock:
            dep = self._latest_depth
            info = self._cam_info

        if info is None:
            h, w = bgr.shape[:2]
            fx = fy = self.cfg.camera.fallback_focal_px
            cx, cy = w * 0.5, h * 0.5
            frame_id = msg.header.frame_id or self.cfg.ros.default_frame_id
        else:
            fx, fy, cx, cy, frame_id = info

        # 1. YOLO 物体検出（RGB のみ）
        result = self.model.predict(
            bgr, conf=self.conf_thresh, imgsz=self.imgsz, device=self.device, verbose=False
        )[0]

        # 2. 手持ちモード時のみ、物体が見つかったフレームで緑床平面を推定
        use_auto_floor = self.mount_cfg.height_m <= 0.0
        floor_mm = (
            fit_floor_plane_invz(bgr, dep, self.cfg.floor_fit)
            if (use_auto_floor and dep is not None and len(result.boxes) > 0)
            else None
        )

        # 3. 各検出枠の 3D 位置（DEPTH / FLOOR ハイブリッド）を計算
        dets = []
        for box in result.boxes:
            cls_id = int(box.cls[0].item())
            cls_name = self.model.names[cls_id]
            conf = float(box.conf[0].item())
            xyxy = tuple(float(v) for v in box.xyxy[0].tolist())
            dets.append(
                estimate_box_3d(
                    bgr,
                    dep,
                    xyxy,
                    cls_name,
                    conf,
                    fx,
                    fy,
                    cx,
                    cy,
                    cfg=self.cfg.depth_3d,
                    mount_cfg=self.mount_cfg,
                    floor_mm_map=floor_mm,
                )
            )

        # FPS 平滑化更新
        dt = max(time.perf_counter() - t0, 1e-6)
        inst_fps = 1.0 / dt
        alpha = self.cfg.ros.fps_ema_alpha
        self._last_fps = inst_fps if self._last_fps == 0.0 else ((1.0 - alpha) * self._last_fps + alpha * inst_fps)

        # 4. 結果配信（JSON・MarkerArray・圧縮確認画像）
        self._publish_results(msg, frame_id, bgr, dets)

    def _publish_results(self, msg: Image, frame_id: str, bgr: np.ndarray, dets):
        """検出結果を JSON / RViz マーカー / 圧縮確認画像として配信する。"""
        if not rclpy.ok():
            return
        payload = {
            "stamp": msg.header.stamp.sec + msg.header.stamp.nanosec / NS_PER_SEC,
            "frame_id": frame_id,
            "fps": round(self._last_fps, 1),
            "objects": dets,
        }
        s_msg = String()
        s_msg.data = json.dumps(payload, ensure_ascii=False)
        self.pub_json.publish(s_msg)

        markers = build_marker_array(
            dets,
            msg.header.stamp,
            frame_id,
            self.cfg.visualization.marker,
            ball_keyword=self.cfg.depth_3d.ball_class_keyword,
        )
        self.pub_markers.publish(markers)

        need_raw = self.pub_debug_raw is not None and self.pub_debug_raw.get_subscription_count() > 0
        need_comp = self.pub_debug is not None and self.pub_debug.get_subscription_count() > 0
        if need_raw or need_comp:
            vis = draw_overlay(bgr, dets, self.cfg.visualization, fps_text=f"YOLO+3D | {self._last_fps:.1f} FPS")
            if need_raw:
                raw_msg = Image()
                raw_msg.header = msg.header
                raw_msg.height, raw_msg.width = vis.shape[:2]
                raw_msg.encoding = "bgr8"
                raw_msg.is_bigendian = False
                raw_msg.step = vis.shape[1] * 3
                raw_msg.data = vis.tobytes()
                self.pub_debug_raw.publish(raw_msg)
            if need_comp:
                ok, buf = cv2.imencode(".jpg", vis, [cv2.IMWRITE_JPEG_QUALITY, self.cfg.visualization.jpeg_quality])
                if ok:
                    cm = CompressedImage()
                    cm.header = msg.header
                    cm.format = "jpeg"
                    cm.data = buf.tobytes()
                    self.pub_debug.publish(cm)


def main():
    rclpy.init()
    node = RealSenseYolo3DNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
