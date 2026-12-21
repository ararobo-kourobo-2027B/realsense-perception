#!/usr/bin/env python3
"""RealSense MCAP rosbag からブレ・暗転を除いた RGB + Aligned Depth ペアを抽出するツール。

設定値は `config/dataset_tools.yaml` で管理します。
"""

import argparse
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np

# リポジトリ直下を import パスに追加（colcon インストール前でも直接実行可能にする）
REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from realsense_perception.bag_reader import load_paired_bag_frames
from realsense_perception.config_loader import DatasetToolsConfig, load_dataset_tools_config
from realsense_perception.image_codec import decode_color, decode_depth


def extract_one_bag(bag_path: str, img_dir: str, dep_dir: str, num_windows: int, cfg: DatasetToolsConfig):
    """1 本の rosbag を等分割し、各区間で最も鮮明な RGB + 深度ペアを保存する。"""
    name = os.path.basename(os.path.normpath(bag_path))
    paired, cam_info = load_paired_bag_frames(bag_path, cfg.topics, cfg.bag)
    if not paired:
        print(f"[{name}] スキップ（有効な RGB/Depth ペアがありません）")
        return 0, cam_info

    # 各フレームの鮮明度（Laplacian 分散）を算出
    sharpness = np.empty(len(paired), dtype=np.float64)
    for i, (_, msg_c, _) in enumerate(paired):
        bgr = decode_color(msg_c)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        sharpness[i] = cv2.Laplacian(gray, cv2.CV_64F).var()

    # 時間区間ごとに最も鮮明なフレームを選択し、ブレ・真っ暗画像を除外
    saved = 0
    for idxs in np.array_split(np.arange(len(paired)), num_windows):
        if len(idxs) == 0:
            continue
        best_i = int(idxs[np.argmax(sharpness[idxs])])
        if sharpness[best_i] < cfg.extract.blur_threshold:
            continue

        _, msg_c, msg_d = paired[best_i]
        bgr = decode_color(msg_c)
        if float(bgr.mean()) < cfg.extract.dark_threshold:
            continue

        dep = decode_depth(msg_d)
        saved += 1
        stem = f"{name}_{saved:04d}"
        cv2.imwrite(
            os.path.join(img_dir, f"{stem}.jpg"),
            bgr,
            [cv2.IMWRITE_JPEG_QUALITY, cfg.extract.jpeg_quality],
        )
        cv2.imwrite(os.path.join(dep_dir, f"{stem}.png"), dep)

    print(f"[{name}] 読込ペア={len(paired)} 保存枚数={saved}")
    return saved, cam_info


def main():
    parser = argparse.ArgumentParser(description="MCAP rosbag から鮮明な RGB + Aligned Depth ペアを抽出")
    parser.add_argument("--bags", nargs="+", required=True, help="抽出対象の rosbag ディレクトリ一覧")
    parser.add_argument("--out", default=os.path.join(os.path.expanduser("~"), "realsense_datasets"))
    parser.add_argument("--config", default=None, help="dataset_tools.yaml のパス（未指定時は既定 YAML）")
    parser.add_argument("--windows", type=int, default=None, help="1 本あたりの分割区間数（未指定時は YAML 設定）")
    args = parser.parse_args()

    cfg = load_dataset_tools_config(args.config)
    num_windows = args.windows if args.windows is not None else cfg.extract.default_windows

    img_dir = os.path.join(args.out, "images")
    dep_dir = os.path.join(args.out, "depth")
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(dep_dir, exist_ok=True)

    total = 0
    saved_info = None
    for bp in args.bags:
        count, ci = extract_one_bag(bp, img_dir, dep_dir, num_windows, cfg)
        total += count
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
        print(f"カメラ設定を保存しました: {info_path}")
    print(f"合計保存ペア数: {total}")


if __name__ == "__main__":
    main()
