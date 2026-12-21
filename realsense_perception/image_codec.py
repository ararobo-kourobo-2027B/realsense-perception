"""ROS 2 `sensor_msgs/msg/Image` を純 NumPy でデコードするユーティリティ。

`cv_bridge` を使わないことで、NumPy 2.x（`~/yolo_venv`）と ROS 2 Jazzy の ABI 競合を防ぎます。
"""

import cv2
import numpy as np

NS_PER_SEC = 1_000_000_000
RGB_CHANNELS = 3
UINT16_BYTES = 2


def decode_color(msg) -> np.ndarray:
    """カラー画像メッセージ（rgb8 / bgr8）を OpenCV 形式の BGR uint8 配列へ変換する。"""
    arr = np.frombuffer(msg.data, dtype=np.uint8)
    row_view = arr.reshape(msg.height, msg.step)[:, : msg.width * RGB_CHANNELS]
    img = row_view.reshape(msg.height, msg.width, RGB_CHANNELS)
    if msg.encoding == "rgb8":
        return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    if msg.encoding == "bgr8":
        return img.copy()
    raise ValueError(f"未対応のカラー画像エンコーディングです: {msg.encoding}")


def decode_depth(msg) -> np.ndarray:
    """深度画像メッセージ（16UC1 / mono16、単位 mm）を uint16 配列へ変換する。"""
    if msg.encoding not in ("16UC1", "mono16"):
        raise ValueError(f"未対応の深度画像エンコーディングです: {msg.encoding}")
    raw = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.step)
    return raw[:, : msg.width * UINT16_BYTES].view(np.uint16).reshape(msg.height, msg.width).copy()


def stamp_ns(msg) -> int:
    """ROS メッセージの header.stamp をナノ秒整数へ変換する。"""
    return int(msg.header.stamp.sec) * NS_PER_SEC + int(msg.header.stamp.nanosec)
