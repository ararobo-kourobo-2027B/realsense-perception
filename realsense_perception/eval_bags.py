#!/usr/bin/env python3
"""録画済み MCAP rosbag に対して YOLO + 深度/床面投影 3D 推定を一括評価し動画出力する。"""

from .venv_bootstrap import import_ultralytics_or_raise

YOLO = import_ultralytics_or_raise()

import argparse
import os
import time
from collections import Counter

import cv2
import numpy as np

from .bag_reader import load_paired_bag_frames
from .config_loader import (
    DatasetToolsConfig,
    PerceptionConfig,
    load_dataset_tools_config,
    load_perception_config,
    resolve_inference_target,
)
from .estimator_3d import estimate_box_3d
from .floor_plane import fit_floor_plane_invz
from .image_codec import decode_color, decode_depth
from .visualizer import draw_overlay


def _pick_preview_tiles(detected_frames, eval_cfg):
    """グリッド一覧に表示する代表フレーム（DEPTH / FLOOR 混在優先）を選ぶ。"""
    picks = []
    floor_items = [x for x in detected_frames if any(d["source"] == "FLOOR" for d in x[2])]
    depth_items = [x for x in detected_frames if all(d["source"] == "DEPTH" for d in x[2])]

    if floor_items and depth_items:
        f_idx = np.linspace(0, len(floor_items) - 1, min(eval_cfg.grid_floor_quota, len(floor_items)), dtype=int)
        d_idx = np.linspace(0, len(depth_items) - 1, min(eval_cfg.grid_depth_quota, len(depth_items)), dtype=int)
        picks.extend(floor_items[i] for i in f_idx)
        picks.extend(depth_items[i] for i in d_idx)
        picks.sort(key=lambda x: x[0])
    elif detected_frames:
        count = min(eval_cfg.grid_tiles_per_bag, len(detected_frames))
        picks = [detected_frames[i] for i in np.linspace(0, len(detected_frames) - 1, count, dtype=int)]

    tw, th = eval_cfg.grid_tile_width, eval_cfg.grid_tile_height
    tiles = [cv2.resize(vis, (tw, th)) for _, vis, _ in picks[: eval_cfg.grid_tiles_per_bag]]
    while len(tiles) < eval_cfg.grid_tiles_per_bag:
        tiles.append(np.zeros((th, tw, 3), dtype=np.uint8))
    return tiles


def evaluate_bag(
    model,
    name: str,
    bag_path: str,
    vid_dir: str,
    p_cfg: PerceptionConfig,
    t_cfg: DatasetToolsConfig,
    conf: float,
    device,
    imgsz: int,
):
    """1 本の rosbag を評価して MP4 動画を書き出し、グリッド用タイルを返す。"""
    paired, cam_info = load_paired_bag_frames(bag_path, t_cfg.topics, t_cfg.bag)
    if not paired or cam_info is None:
        print(f"[{name}] スキップ（空データまたは必須トピック不足）")
        return None

    fx, fy = float(cam_info.k[0]), float(cam_info.k[4])
    cx, cy = float(cam_info.k[2]), float(cam_info.k[5])
    w, h = int(cam_info.width), int(cam_info.height)

    vid_path = os.path.join(vid_dir, f"{name}_yolo3d.mp4")
    fourcc = cv2.VideoWriter_fourcc(*t_cfg.eval.video_codec)
    writer = cv2.VideoWriter(vid_path, fourcc, t_cfg.eval.video_fps, (w, h))

    src_counts = {}
    t_total = 0.0
    detected_frames = []

    for idx, (_, msg_c, msg_d) in enumerate(paired):
        bgr = decode_color(msg_c)
        dep = decode_depth(msg_d)

        t0 = time.perf_counter()
        result = model.predict(bgr, conf=conf, imgsz=imgsz, device=device, verbose=False)[0]
        floor_mm = fit_floor_plane_invz(bgr, dep, p_cfg.floor_fit) if len(result.boxes) > 0 else None

        dets = []
        for box in result.boxes:
            cls_id = int(box.cls[0].item())
            cls_name = model.names[cls_id]
            score = float(box.conf[0].item())
            xyxy = tuple(float(v) for v in box.xyxy[0].tolist())
            det = estimate_box_3d(
                bgr,
                dep,
                xyxy,
                cls_name,
                score,
                fx,
                fy,
                cx,
                cy,
                cfg=p_cfg.depth_3d,
                mount_cfg=p_cfg.camera.fixed_mount,
                floor_mm_map=floor_mm,
            )
            dets.append(det)
            src_counts.setdefault(cls_name, Counter())[det["source"]] += 1

        dt = max(time.perf_counter() - t0, 1e-6)
        t_total += dt
        vis = draw_overlay(bgr, dets, p_cfg.visualization, fps_text=f"{name} | {1.0 / dt:.0f} FPS")
        writer.write(vis)
        if dets:
            detected_frames.append((idx, vis, dets))

    writer.release()
    avg_fps = len(paired) / max(t_total, 1e-6)
    summary = {k: dict(v) for k, v in src_counts.items()}
    print(f"[{name}] 枚数={len(paired)} 検出枚数={len(detected_frames)} 平均FPS={avg_fps:.1f} {summary} -> {vid_path}")
    return _pick_preview_tiles(detected_frames, t_cfg.eval)


def main():
    parser = argparse.ArgumentParser(description="MCAP rosbag に対する YOLO + 3D 推定の一括評価")
    parser.add_argument("--config", default=None, help="perception.yaml のパス（未指定時はパッケージ既定）")
    parser.add_argument("--tools-config", default=None, help="dataset_tools.yaml のパス")
    parser.add_argument("--model", default=None, help="YOLO 重みファイル（未指定時は YAML 設定）")
    parser.add_argument("--bags-dir", default=os.path.join(os.path.expanduser("~"), "realsense_bags"))
    parser.add_argument(
        "--out-dir",
        default=os.path.join(os.path.expanduser("~"), "realsense_datasets", "perception"),
    )
    parser.add_argument("--conf", type=float, default=None, help="信頼度しきい値（未指定時は YAML 設定）")
    parser.add_argument("--cpu", action="store_true", help="CPU モードで評価する（既定は GPU モード）")
    parser.add_argument("--imgsz", type=int, default=-1, help="推論解像度の上書き（未指定時は GPU=640 / CPU=416）")
    parser.add_argument("--device", default=None, help="0 / auto / cpu（未指定時は YAML 設定）")
    args = parser.parse_args()

    p_cfg = load_perception_config(args.config)
    t_cfg = load_dataset_tools_config(args.tools_config)

    model_path = args.model or p_cfg.model.weights_path
    conf = args.conf if args.conf is not None else t_cfg.eval.default_conf
    device, imgsz = resolve_inference_target(
        p_cfg.model,
        use_cpu=(args.cpu or p_cfg.model.use_cpu),
        device_override=(args.device or ""),
        imgsz_override=args.imgsz,
    )
    mode_label = "CPU" if device == "cpu" else f"GPU:{device}"
    print(f"評価開始: mode={mode_label}, imgsz={imgsz}, conf={conf}")

    vid_dir = os.path.join(args.out_dir, "videos")
    os.makedirs(vid_dir, exist_ok=True)

    bag_dirs = sorted(
        os.path.join(args.bags_dir, d)
        for d in os.listdir(args.bags_dir)
        if os.path.isdir(os.path.join(args.bags_dir, d))
    )

    model = YOLO(model_path)
    dummy = np.zeros((p_cfg.model.warmup_height, p_cfg.model.warmup_width, 3), dtype=np.uint8)
    model.predict(dummy, imgsz=imgsz, device=device, verbose=False)

    rows = []
    for bp in bag_dirs:
        tiles = evaluate_bag(model, os.path.basename(bp), bp, vid_dir, p_cfg, t_cfg, conf, device, imgsz)
        if tiles is not None:
            rows.append(np.hstack(tiles))

    if rows:
        grid_path = os.path.join(args.out_dir, "yolo3d_demo_grid.jpg")
        cv2.imwrite(grid_path, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, t_cfg.eval.grid_jpeg_quality])
        print(f"一覧画像を保存しました: {grid_path}")


if __name__ == "__main__":
    main()
