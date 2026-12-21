#!/usr/bin/env python3
"""Evaluate a YOLO model + Hybrid Depth/Floor 3D estimator across MCAP rosbags."""

import argparse
import os
import sys
import time
from collections import Counter

import cv2
import numpy as np
import rosbag2_py
import torch
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import CameraInfo, Image
from ultralytics import YOLO

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from depth_3d_utils import (
    decode_color,
    decode_depth,
    draw_overlay,
    estimate_box_3d,
    fit_floor_plane_invz,
    stamp_ns,
)

COLOR_TOPIC = "/camera/camera/color/image_raw"
DEPTH_TOPIC = "/camera/camera/aligned_depth_to_color/image_raw"
INFO_TOPIC = "/camera/camera/color/camera_info"
MAX_PAIR_DT_NS = 40_000_000  # 40 ms


def eval_bag(model: YOLO, name: str, bag_path: str, vid_dir: str, conf: float, device):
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
            colors.append((stamp_ns(msg), msg))
        elif topic == DEPTH_TOPIC:
            msg = deserialize_message(data, Image)
            depths.append((stamp_ns(msg), msg))
        elif topic == INFO_TOPIC and cam_info is None:
            cam_info = deserialize_message(data, CameraInfo)

    if not colors or not depths or cam_info is None:
        print(f"[{name}] skipped (empty or missing streams)")
        return None

    depths.sort(key=lambda x: x[0])
    depth_stamps = np.array([x[0] for x in depths], dtype=np.int64)

    fx, fy = float(cam_info.k[0]), float(cam_info.k[4])
    cx, cy = float(cam_info.k[2]), float(cam_info.k[5])
    w, h = int(cam_info.width), int(cam_info.height)

    vid_path = os.path.join(vid_dir, f"{name}_yolo3d.mp4")
    writer = cv2.VideoWriter(vid_path, cv2.VideoWriter_fourcc(*"mp4v"), 15.0, (w, h))

    start_idx = 1 if len(colors) >= 2 and (colors[1][0] - colors[0][0]) > 2_000_000_000 else 0
    src_counts = {}
    t_total = 0.0
    n_frames = 0
    detected_frames = []

    for idx in range(start_idx, len(colors)):
        c_ts, msg_c = colors[idx]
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

        bgr = decode_color(msg_c)
        dep = decode_depth(depths[best_d][1])

        t0 = time.perf_counter()
        res = model.predict(bgr, conf=conf, imgsz=640, device=device, verbose=False)[0]
        floor_mm = fit_floor_plane_invz(bgr, dep) if len(res.boxes) > 0 else None

        dets = []
        for b in res.boxes:
            cid = int(b.cls[0].item())
            cname = model.names[cid]
            score = float(b.conf[0].item())
            xyxy = tuple(float(v) for v in b.xyxy[0].tolist())
            d = estimate_box_3d(bgr, dep, xyxy, cname, score, fx, fy, cx, cy, floor_mm_map=floor_mm)
            dets.append(d)
            src_counts.setdefault(cname, Counter())[d["source"]] += 1

        dt = time.perf_counter() - t0
        t_total += dt
        n_frames += 1
        vis = draw_overlay(bgr, dets, fps_text=f"{name} | {1.0 / max(dt, 1e-6):.0f} FPS")
        writer.write(vis)
        if dets:
            detected_frames.append((idx, vis, dets))

    writer.release()
    avg_fps = n_frames / max(t_total, 1e-6)
    summary = {k: dict(v) for k, v in src_counts.items()}
    print(f"[{name}] frames={n_frames} det_frames={len(detected_frames)} avg_fps={avg_fps:.1f} {summary} -> {vid_path}")

    picks = []
    floor_items = [x for x in detected_frames if any(d["source"] == "FLOOR" for d in x[2])]
    depth_items = [x for x in detected_frames if all(d["source"] == "DEPTH" for d in x[2])]
    if floor_items and depth_items:
        f_idx = np.linspace(0, len(floor_items) - 1, min(2, len(floor_items)), dtype=int)
        d_idx = np.linspace(0, len(depth_items) - 1, min(2, len(depth_items)), dtype=int)
        picks.extend(floor_items[i] for i in f_idx)
        picks.extend(depth_items[i] for i in d_idx)
        picks.sort(key=lambda x: x[0])
    elif detected_frames:
        p_idx = np.linspace(0, len(detected_frames) - 1, min(4, len(detected_frames)), dtype=int)
        picks = [detected_frames[i] for i in p_idx]

    tiles = [cv2.resize(vis, (420, 315)) for _, vis, _ in picks[:4]]
    while len(tiles) < 4:
        tiles.append(np.zeros((315, 420, 3), dtype=np.uint8))
    return tiles


def main():
    parser = argparse.ArgumentParser(description="Evaluate YOLO + Hybrid 3D across MCAP rosbags.")
    parser.add_argument("--model", default=os.path.join(REPO_ROOT, "weights", "best.pt"))
    parser.add_argument("--bags-dir", default=os.path.join(os.path.expanduser("~"), "realsense_bags"))
    parser.add_argument("--out-dir", default=os.path.join(os.path.expanduser("~"), "realsense_datasets", "perception"))
    parser.add_argument("--conf", type=float, default=0.60)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    raw_dev = str(args.device).strip()
    if raw_dev.lower() == "auto":
        device = 0 if torch.cuda.is_available() else "cpu"
    elif raw_dev.isdigit():
        device = int(raw_dev) if torch.cuda.is_available() else "cpu"
    else:
        device = raw_dev
    vid_dir = os.path.join(args.out_dir, "videos")
    os.makedirs(vid_dir, exist_ok=True)

    bag_dirs = sorted(
        os.path.join(args.bags_dir, d)
        for d in os.listdir(args.bags_dir)
        if os.path.isdir(os.path.join(args.bags_dir, d))
    )

    model = YOLO(args.model)
    _ = model.predict(np.zeros((480, 640, 3), dtype=np.uint8), imgsz=640, device=device, verbose=False)

    rows = []
    for bp in bag_dirs:
        name = os.path.basename(bp)
        tiles = eval_bag(model, name, bp, vid_dir, args.conf, device)
        if tiles is not None:
            rows.append(np.hstack(tiles))

    if rows:
        grid_path = os.path.join(args.out_dir, "yolo3d_demo_grid.jpg")
        cv2.imwrite(grid_path, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 92])
        print(f"Saved grid: {grid_path}")


if __name__ == "__main__":
    main()
