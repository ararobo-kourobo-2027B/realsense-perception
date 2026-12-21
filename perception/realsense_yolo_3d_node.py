#!/usr/bin/env python3
"""Real-time ROS 2 Jazzy node: YOLO11n + Aligned Depth + Floor-Projection 3D detector.

Works with:
- ros2 bag play
- Live Intel RealSense D435 / D435i (realsense2_camera)
- Unity Kourobo2027_SimScene.unity
- Jetson Orin Nano (TensorRT best.engine supported via model_path param)
"""

import json
import os
import sys
import threading
import time

import cv2
import numpy as np
import rclpy
import torch
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CameraInfo, CompressedImage, Image
from std_msgs.msg import String
from visualization_msgs.msg import Marker, MarkerArray
from ultralytics import YOLO

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)
DEFAULT_MODEL_PATH = os.path.join(REPO_ROOT, "weights", "best.pt")

if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from depth_3d_utils import (
    decode_color,
    decode_depth,
    draw_overlay,
    estimate_box_3d,
    fit_floor_plane_invz,
)


class RealSenseYolo3DNode(Node):
    def __init__(self):
        super().__init__("realsense_yolo_3d")

        self.declare_parameter("model_path", DEFAULT_MODEL_PATH)
        self.declare_parameter("color_topic", "/camera/camera/color/image_raw")
        self.declare_parameter("depth_topic", "/camera/camera/aligned_depth_to_color/image_raw")
        self.declare_parameter("camera_info_topic", "/camera/camera/color/camera_info")
        self.declare_parameter("conf_thresh", 0.45)
        self.declare_parameter("imgsz", 640)
        self.declare_parameter("device", "auto")
        # 0.0 = auto green-floor plane fit (for handheld rosbags). >0 = fixed robot mount height [m].
        self.declare_parameter("camera_height_m", 0.0)
        self.declare_parameter("camera_pitch_deg", 25.0)
        self.declare_parameter("publish_debug", True)
        self.declare_parameter("qos_reliable", False)

        model_path = self.get_parameter("model_path").value
        self.conf_thresh = float(self.get_parameter("conf_thresh").value)
        self.imgsz = int(self.get_parameter("imgsz").value)
        raw_device = str(self.get_parameter("device").value).strip()
        if raw_device.lower() == "auto":
            self.device = 0 if torch.cuda.is_available() else "cpu"
        elif raw_device.isdigit():
            if torch.cuda.is_available():
                self.device = int(raw_device)
            else:
                self.get_logger().warn(f"CUDA unavailable; falling back from device={raw_device} to cpu")
                self.device = "cpu"
        else:
            self.device = raw_device
        self.cam_height_m = float(self.get_parameter("camera_height_m").value)
        self.cam_pitch_deg = float(self.get_parameter("camera_pitch_deg").value)
        self.publish_debug = bool(self.get_parameter("publish_debug").value)
        qos_reliable = bool(self.get_parameter("qos_reliable").value)

        color_topic = self.get_parameter("color_topic").value
        depth_topic = self.get_parameter("depth_topic").value
        info_topic = self.get_parameter("camera_info_topic").value

        self.get_logger().info(f"Loading YOLO model: {model_path} (device={self.device})")
        self.model = YOLO(model_path)
        _ = self.model.predict(
            np.zeros((480, 640, 3), dtype=np.uint8),
            imgsz=self.imgsz,
            device=self.device,
            verbose=False,
        )

        self._lock = threading.Lock()
        self._latest_depth = None
        self._cam_info = None
        self._last_fps = 0.0

        reliability = ReliabilityPolicy.RELIABLE if qos_reliable else ReliabilityPolicy.BEST_EFFORT
        sub_qos = QoSProfile(depth=1, reliability=reliability, history=HistoryPolicy.KEEP_LAST)

        self.create_subscription(CameraInfo, info_topic, self._on_info, sub_qos)
        self.create_subscription(Image, depth_topic, self._on_depth, sub_qos)
        self.create_subscription(Image, color_topic, self._on_color, sub_qos)

        self.pub_json = self.create_publisher(String, "/perception/objects_json", 10)
        self.pub_markers = self.create_publisher(MarkerArray, "/perception/markers", 10)
        self.pub_debug = (
            self.create_publisher(CompressedImage, "/perception/debug_image/compressed", 1)
            if self.publish_debug
            else None
        )

        self.get_logger().info(
            f"Ready! Subscribed: color={color_topic}, depth={depth_topic}, info={info_topic}, "
            f"reliability={'RELIABLE' if qos_reliable else 'BEST_EFFORT'} (depth=1)"
        )

    def _on_info(self, msg: CameraInfo):
        with self._lock:
            self._cam_info = (
                float(msg.k[0]),
                float(msg.k[4]),
                float(msg.k[2]),
                float(msg.k[5]),
                msg.header.frame_id or "camera_color_optical_frame",
            )

    def _on_depth(self, msg: Image):
        try:
            dep = decode_depth(msg)
        except Exception as exc:
            self.get_logger().warn(f"Depth decode failed: {exc}")
            return
        with self._lock:
            self._latest_depth = dep

    def _on_color(self, msg: Image):
        t0 = time.perf_counter()
        try:
            bgr = decode_color(msg)
        except Exception as exc:
            self.get_logger().warn(f"Color decode failed: {exc}")
            return

        with self._lock:
            dep = self._latest_depth
            info = self._cam_info

        if info is None:
            h, w = bgr.shape[:2]
            fx = fy = 617.4
            cx, cy = w * 0.5, h * 0.5
            frame_id = msg.header.frame_id or "camera_color_optical_frame"
        else:
            fx, fy, cx, cy, frame_id = info

        res = self.model.predict(
            bgr, conf=self.conf_thresh, imgsz=self.imgsz, device=self.device, verbose=False
        )[0]

        use_fixed_floor = self.cam_height_m > 0.0
        floor_mm = (
            fit_floor_plane_invz(bgr, dep)
            if (not use_fixed_floor and dep is not None and len(res.boxes) > 0)
            else None
        )

        dets = []
        for b in res.boxes:
            cid = int(b.cls[0].item())
            cname = self.model.names[cid]
            conf = float(b.conf[0].item())
            xyxy = tuple(float(v) for v in b.xyxy[0].tolist())
            d = estimate_box_3d(
                bgr,
                dep,
                xyxy,
                cname,
                conf,
                fx,
                fy,
                cx,
                cy,
                floor_mm_map=floor_mm,
                cam_height_m=self.cam_height_m if use_fixed_floor else None,
                cam_pitch_deg=self.cam_pitch_deg if use_fixed_floor else None,
            )
            dets.append(d)

        dt = max(time.perf_counter() - t0, 1e-6)
        inst_fps = 1.0 / dt
        self._last_fps = inst_fps if self._last_fps == 0.0 else (0.8 * self._last_fps + 0.2 * inst_fps)

        # 1. Publish JSON object list
        payload = {
            "stamp": msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9,
            "frame_id": frame_id,
            "fps": round(self._last_fps, 1),
            "objects": dets,
        }
        s_msg = String()
        s_msg.data = json.dumps(payload, ensure_ascii=False)
        self.pub_json.publish(s_msg)

        # 2. Publish RViz MarkerArray (in camera optical frame: +X right, +Y down, +Z forward)
        ma = MarkerArray()
        clear_m = Marker()
        clear_m.header.stamp = msg.header.stamp
        clear_m.header.frame_id = frame_id
        clear_m.action = Marker.DELETEALL
        ma.markers.append(clear_m)

        for i, d in enumerate(dets):
            if d["fwd_m"] is None:
                continue
            m = Marker()
            m.header.stamp = msg.header.stamp
            m.header.frame_id = frame_id
            m.ns = "yolo_3d"
            m.id = i * 2
            m.type = Marker.SPHERE if "ball" in d["class"] else Marker.CYLINDER
            m.action = Marker.ADD
            m.pose.position.x = float(-d["left_m"])
            m.pose.position.y = float(-d["up_m"])
            m.pose.position.z = float(d["fwd_m"])
            m.pose.orientation.w = 1.0
            if "ball" in d["class"]:
                m.scale.x = m.scale.y = m.scale.z = 0.20
                m.color.r, m.color.g, m.color.b, m.color.a = 0.1, 0.6, 1.0, 0.85
            else:
                m.scale.x = m.scale.y = 0.27
                m.scale.z = 0.25
                m.color.r, m.color.g, m.color.b, m.color.a = 0.1, 0.9, 0.2, 0.65
            ma.markers.append(m)

            t = Marker()
            t.header = m.header
            t.ns = "yolo_3d_text"
            t.id = i * 2 + 1
            t.type = Marker.TEXT_VIEW_FACING
            t.action = Marker.ADD
            t.pose.position.x = m.pose.position.x
            t.pose.position.y = m.pose.position.y - 0.18
            t.pose.position.z = m.pose.position.z
            t.scale.z = 0.08
            t.color.r = t.color.g = t.color.b = t.color.a = 1.0
            t.text = f"{d['class']} {d['fwd_m']:.2f}m [{d['source']}]"
            ma.markers.append(t)

        self.pub_markers.publish(ma)

        # 3. Publish compressed debug visualization
        if self.pub_debug is not None:
            vis = draw_overlay(bgr, dets, fps_text=f"YOLO+3D | {self._last_fps:.1f} FPS")
            ok, buf = cv2.imencode(".jpg", vis, [cv2.IMWRITE_JPEG_QUALITY, 75])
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
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
