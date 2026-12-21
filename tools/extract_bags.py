#!/usr/bin/env python3
"""Extract sharp, synced RGB + Aligned Depth pairs and previews from RealSense MCAP rosbags."""

import argparse
import json
import os
import cv2
import numpy as np
import rosbag2_py
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import CameraInfo, Image

COLOR_TOPIC = "/camera/camera/color/image_raw"
DEPTH_TOPIC = "/camera/camera/aligned_depth_to_color/image_raw"
INFO_TOPIC = "/camera/camera/color/camera_info"

MAX_PAIR_DT_NS = 40_000_000  # 40 ms
BLUR_FLOOR = 30.0
DARK_FLOOR = 15.0


def decode_color(msg: Image) -> np.ndarray:
    arr = np.frombuffer(msg.data, dtype=np.uint8)
    row = arr.reshape(msg.height, msg.step)[:, : msg.width * 3].reshape(msg.height, msg.width, 3)
    if msg.encoding == "rgb8":
        return cv2.cvtColor(row, cv2.COLOR_RGB2BGR)
    if msg.encoding == "bgr8":
        return row.copy()
    raise ValueError(f"Unsupported color encoding: {msg.encoding}")


def decode_depth(msg: Image) -> np.ndarray:
    if msg.encoding not in ("16UC1", "mono16"):
        raise ValueError(f"Unsupported depth encoding: {msg.encoding}")
    raw = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.step)
    return raw[:, : msg.width * 2].view(np.uint16).reshape(msg.height, msg.width).copy()


def stamp_ns(msg) -> int:
    return int(msg.header.stamp.sec) * 1_000_000_000 + int(msg.header.stamp.nanosec)


def extract_bag(bag_path: str, img_dir: str, dep_dir: str, num_windows: int):
    name = os.path.basename(os.path.normpath(bag_path))
    reader = rosbag2_py.SequentialReader()
    reader.open(
        rosbag2_py.StorageOptions(uri=bag_path, storage_id="mcap"),
        rosbag2_py.ConverterOptions(input_serialization_format="cdr", output_serialization_format="cdr"),
    )

    colors = []
    depths = []
    cam_info = None
    while reader.has_next():
        topic, data, _ = reader.read_next()
        if topic == COLOR_TOPIC:
            msg = deserialize_message(data, Image)
            colors.append((stamp_ns(msg), data))
        elif topic == DEPTH_TOPIC:
            msg = deserialize_message(data, Image)
            depths.append((stamp_ns(msg), data))
        elif topic == INFO_TOPIC and cam_info is None:
            cam_info = deserialize_message(data, CameraInfo)

    if not colors or not depths:
        print(f"[{name}] skipped (color={len(colors)}, depth={len(depths)})")
        return 0, cam_info

    depths.sort(key=lambda x: x[0])
    depth_stamps = np.array([x[0] for x in depths], dtype=np.int64)

    sharpness = np.empty(len(colors), dtype=np.float64)
    for i, (_, raw) in enumerate(colors):
        bgr = decode_color(deserialize_message(raw, Image))
        sharpness[i] = cv2.Laplacian(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()

    valid_indices = list(range(len(colors)))
    if len(colors) >= 2 and (colors[1][0] - colors[0][0]) > 2_000_000_000:
        valid_indices = valid_indices[1:]
        print(f"[{name}] dropped stale leading frame #0")

    saved = 0
    for idxs in np.array_split(valid_indices, num_windows):
        if len(idxs) == 0:
            continue
        best_i = int(idxs[np.argmax(sharpness[idxs])])
        if sharpness[best_i] < BLUR_FLOOR:
            continue
        c_ts, c_raw = colors[best_i]
        bgr = decode_color(deserialize_message(c_raw, Image))
        if float(bgr.mean()) < DARK_FLOOR:
            continue

        pos = int(np.searchsorted(depth_stamps, c_ts))
        cands = []
        if pos < len(depths):
            cands.append(pos)
        if pos > 0:
            cands.append(pos - 1)
        if not cands:
            continue
        best_d = min(cands, key=lambda j: abs(int(depth_stamps[j]) - c_ts))
        if abs(int(depth_stamps[best_d]) - c_ts) > MAX_PAIR_DT_NS:
            continue

        dep = decode_depth(deserialize_message(depths[best_d][1], Image))
        saved += 1
        stem = f"{name}_{saved:04d}"
        cv2.imwrite(os.path.join(img_dir, f"{stem}.jpg"), bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
        cv2.imwrite(os.path.join(dep_dir, f"{stem}.png"), dep)

    print(f"[{name}] color={len(colors)} depth={len(depths)} saved={saved}")
    return saved, cam_info


def main():
    parser = argparse.ArgumentParser(description="Extract sharp RGB + Aligned Depth pairs from MCAP rosbags.")
    parser.add_argument("--bags", nargs="+", required=True, help="Paths to rosbag directories")
    parser.add_argument("--out", default=os.path.join(os.path.expanduser("~"), "realsense_datasets"))
    parser.add_argument("--windows", type=int, default=100, help="Time windows per bag")
    args = parser.parse_args()

    img_dir = os.path.join(args.out, "images")
    dep_dir = os.path.join(args.out, "depth")
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(dep_dir, exist_ok=True)

    total = 0
    saved_info = None
    for bp in args.bags:
        n, ci = extract_bag(bp, img_dir, dep_dir, args.windows)
        total += n
        if saved_info is None and ci is not None:
            saved_info = {
                "width": int(ci.width),
                "height": int(ci.height),
                "distortion_model": ci.distortion_model,
                "k": [float(x) for x in ci.k],
                "d": [float(x) for x in ci.d],
                "p": [float(x) for x in ci.p],
                "frame_id": ci.header.frame_id,
            }

    if saved_info is not None:
        info_path = os.path.join(args.out, "camera_info.json")
        with open(info_path, "w", encoding="utf-8") as f:
            json.dump(saved_info, f, indent=2)
        print(f"Saved {info_path}")
    print(f"TOTAL SAVED PAIRS: {total}")


if __name__ == "__main__":
    main()
