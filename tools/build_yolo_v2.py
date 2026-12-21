#!/usr/bin/env python3
"""床平面の深度引き算を使って YOLO 学習用 `yolo_v2` データセットを作成するスクリプト。

すべてのしきい値と採用フレーム一覧は `config/dataset_tools.yaml` の `auto_label_v2` で管理します。
"""

import argparse
import glob
import os
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

# リポジトリ直下を import パスに追加
REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from realsense_perception.config_loader import load_dataset_tools_config
from realsense_perception.floor_plane import fit_floor_plane_invz


def _ellipse_kernel(size_px: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size_px, size_px))


def find_blue_ball_on_floor(bgr: np.ndarray, dep: np.ndarray, floor_mm: np.ndarray, cfg: dict):
    """床面より手前に飛び出た丸い青領域を検出し、ブルーシートの誤検出を避ける。"""
    h, w = bgr.shape[:2]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    color_mask = cv2.inRange(hsv, tuple(cfg["hsv_low"]), tuple(cfg["hsv_high"]))
    above_floor = (dep > cfg["min_depth_mm"]) & (dep < floor_mm - cfg["height_above_floor_mm"])
    mask = ((color_mask > 0) & above_floor).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, _ellipse_kernel(cfg["open_kernel_px"]))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, _ellipse_kernel(cfg["close_kernel_px"]))

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hue_lo, hue_hi = cfg["preferred_hue_range"]
    border = cfg["border_margin_px"]
    best = None
    best_score = 0.0

    for c in contours:
        area = cv2.contourArea(c)
        if area < cfg["min_area_px"]:
            continue
        bx, by, bw, bh = cv2.boundingRect(c)
        if by < int(h * cfg["min_top_ratio"]) or bx <= border or (bx + bw) >= w - border:
            continue
        if bw > cfg["max_box_px"] or bh > cfg["max_box_px"]:
            continue
        aspect = min(bw, bh) / max(bw, bh)
        extent = area / max(1.0, bw * bh)
        if aspect < cfg["min_aspect_ratio"] or extent < cfg["min_extent"]:
            continue

        # ボール特有のティール寄り青色相を優先し、濃いブルーシートを抑制
        c_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.drawContours(c_mask, [c], -1, 255, -1)
        med_hue = float(np.median(hsv[:, :, 0][c_mask > 0]))
        hue_bonus = cfg["preferred_hue_bonus"] if hue_lo <= med_hue <= hue_hi else cfg["other_hue_bonus"]
        score = area * extent * aspect * hue_bonus
        if score > best_score:
            best_score = score
            best = (bx, by, bx + bw, by + bh)
    return best


def _find_bucket_with_ball(contours, ball_box, w: int, h: int, cfg: dict):
    """検出済みボール枠を囲む最大の深度差分ブロックをバケツとして抽出する。"""
    bl, bt, br, bb = ball_box
    bcx, bcy = (bl + br) * 0.5, (bt + bb) * 0.5
    bw_b, bh_b = br - bl, bb - bt
    pad_x = cfg["match_pad_x_px"]
    pad_top = cfg["match_pad_y_top_px"]
    pad_bot = cfg["match_pad_y_bot_px"]

    best = None
    best_area = 0.0
    for c in contours:
        area = cv2.contourArea(c)
        if area < cfg["min_area_px"]:
            continue
        bx, by, bw, bh = cv2.boundingRect(c)
        if bx - pad_x <= bcx <= bx + bw + pad_x and by - pad_top <= bcy <= by + bh + pad_bot:
            if area > best_area:
                best_area = area
                best = (bx, by, bx + bw, by + bh)

    if best is None:
        return (
            max(0, int(bl - bw_b * cfg["fallback_pad_x_ratio"])),
            max(0, int(bt - bh_b * cfg["fallback_pad_top_ratio"])),
            min(w - 1, int(br + bw_b * cfg["fallback_pad_x_ratio"])),
            min(h - 1, int(bb + bh_b * cfg["fallback_pad_bot_ratio"])),
        )

    bx0, by0, bx1, by1 = best
    max_w = bw_b * cfg["max_width_ratio"]
    max_h = bh_b * cfg["max_height_ratio"]
    if (bx1 - bx0) > max_w:
        cx = (bl + br) * 0.5
        bx0 = max(bx0, int(cx - max_w * 0.5))
        bx1 = min(bx1, int(cx + max_w * 0.5))
    if (by1 - by0) > max_h:
        by0 = max(by0, int(bb - max_h * cfg["clamped_top_ratio"]))
        by1 = min(by1, int(bb + bh_b * cfg["clamped_bot_ratio"]))

    bx0 = min(bx0, max(0, int(bl - bw_b * cfg["min_contain_x_ratio"])))
    bx1 = max(bx1, min(w - 1, int(br + bw_b * cfg["min_contain_x_ratio"])))
    by0 = min(by0, max(0, int(bt - bh_b * cfg["min_contain_top_ratio"])))
    by1 = max(by1, min(h - 1, int(bb + bh_b * cfg["min_contain_bot_ratio"])))
    pad = cfg["output_pad_px"]
    return (max(0, bx0 - pad), max(0, by0 - pad), min(w - 1, bx1 + pad), min(h - 1, by1 + pad))


def _find_bucket_only(contours, green_floor, blue_tarp, w: int, h: int, cfg: dict):
    """空の透明バケツを、面積・形状・床支持率・ブルーシート除外から選ぶ。"""
    border = cfg["border_margin_px"]
    best = None
    best_score = 0.0
    for c in contours:
        area = cv2.contourArea(c)
        if area < cfg["min_area_px"]:
            continue
        bx, by, bw, bh = cv2.boundingRect(c)
        if bw > cfg["max_width_px"] or bh > cfg["max_height_px"] or bx <= border or (bx + bw) >= w - border:
            continue
        if float((blue_tarp[by : by + bh, bx : bx + bw] > 0).mean()) > cfg["max_blue_tarp_ratio"]:
            continue
        if bw / max(1.0, bh) > cfg["max_w_over_h"] or bh / max(1.0, bw) > cfg["max_h_over_w"]:
            continue

        sup_y0 = min(h - 1, by + bh - cfg["support_top_offset_px"])
        sup_y1 = min(h, by + bh + cfg["support_bot_offset_px"])
        sup_x0 = max(0, bx - cfg["support_pad_x_px"])
        sup_x1 = min(w, bx + bw + cfg["support_pad_x_px"])
        bot_band = green_floor[sup_y0:sup_y1, sup_x0:sup_x1]
        floor_support = float((bot_band > 0).mean()) if bot_band.size else 0.0
        if floor_support < cfg["min_floor_support"]:
            continue

        cx_norm = (bx + bw * 0.5) / w
        center_bonus = 1.0 - cfg["center_penalty_weight"] * abs(cx_norm - cfg["center_target_ratio"])
        base = cfg["score_base_offset"]
        score = area * (base + floor_support) * (base + (by + bh * 0.5) / h) * center_bonus
        if score > best_score:
            best_score = score
            best = (bx, by, bx + bw, by + bh)

    if best is None:
        return None
    bx0, by0, bx1, by1 = best
    pad = cfg["output_pad_px"]
    return (max(0, bx0 - pad), max(0, by0 - pad), min(w - 1, bx1 + pad), min(h - 1, by1 + pad))


def find_bucket_on_floor(bgr: np.ndarray, dep: np.ndarray, floor_mm: np.ndarray, cfg: dict, ball_box=None):
    """床平面より手前に飛び出た領域と深度抜け領域を合成し、透明バケツの枠を返す。"""
    h, w = bgr.shape[:2]
    closer = (
        (dep > cfg["min_depth_mm"])
        & (dep < floor_mm - cfg["height_above_floor_mm"])
        & (floor_mm < cfg["closer_max_floor_mm"])
    )
    dropout = (dep == 0) & (floor_mm < cfg["dropout_max_floor_mm"]) & (floor_mm > cfg["dropout_min_floor_mm"])
    mask = (closer | dropout).astype(np.uint8) * 255

    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    green_floor = cv2.inRange(hsv, tuple(cfg["green_hsv_low"]), tuple(cfg["green_hsv_high"]))
    blue_tarp = cv2.inRange(hsv, tuple(cfg["blue_tarp_hsv_low"]), tuple(cfg["blue_tarp_hsv_high"]))

    floor_rows = np.where((green_floor > 0).mean(axis=1) > cfg["floor_row_ratio"])[0]
    y_horizon = int(floor_rows[0]) if len(floor_rows) > 0 else int(h * cfg["default_horizon_ratio"])
    mask[: max(0, y_horizon - cfg["horizon_up_margin_px"]), :] = 0

    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, _ellipse_kernel(cfg["open_kernel_px"]))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, _ellipse_kernel(cfg["close_kernel_px"]))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if ball_box is not None:
        return _find_bucket_with_ball(contours, ball_box, w, h, cfg["with_ball"])
    return _find_bucket_only(contours, green_floor, blue_tarp, w, h, cfg["bucket_only"])


def to_yolo_line(cls_id: int, box, w: int, h: int) -> str:
    """画素座標 (x0, y0, x1, y1) を YOLO 正規化フォーマットへ変換する。"""
    x0, y0, x1, y1 = [max(0.0, min(float(lim), float(v))) for v, lim in zip(box, (w, h, w, h))]
    return f"{cls_id} {(x0 + x1) * 0.5 / w:.6f} {(y0 + y1) * 0.5 / h:.6f} {(x1 - x0) / w:.6f} {(y1 - y0) / h:.6f}"


def main():
    parser = argparse.ArgumentParser(description="床平面引き算で yolo_v2 データセットを自動生成")
    parser.add_argument(
        "--root",
        default=os.environ.get("REALSENSE_DATASETS", os.path.join(os.path.expanduser("~"), "realsense_datasets")),
    )
    parser.add_argument("--config", default=None, help="dataset_tools.yaml のパス")
    args = parser.parse_args()

    t_cfg = load_dataset_tools_config(args.config)
    al_cfg = t_cfg.auto_label_v2
    v1_root = os.path.join(args.root, "yolo_v1")
    v2_root = os.path.join(args.root, "yolo_v2")
    img_dir = os.path.join(args.root, "images")
    dep_dir = os.path.join(args.root, "depth")

    if os.path.isdir(v2_root):
        shutil.rmtree(v2_root)
    for split in ("train", "val"):
        os.makedirs(os.path.join(v2_root, "images", split), exist_ok=True)
        os.makedirs(os.path.join(v2_root, "labels", split), exist_ok=True)

    # 既存の yolo_v1（机上カット）が存在すればそのまま引き継ぐ
    if os.path.isdir(v1_root):
        for split in ("train", "val"):
            for p in sorted(glob.glob(os.path.join(v1_root, "images", split, "*.jpg"))):
                name = os.path.basename(p)
                stem = os.path.splitext(name)[0]
                shutil.copy2(p, os.path.join(v2_root, "images", split, name))
                shutil.copy2(
                    os.path.join(v1_root, "labels", split, f"{stem}.txt"),
                    os.path.join(v2_root, "labels", split, f"{stem}.txt"),
                )

    frames = al_cfg.curated_frames
    splits = {
        "train": (
            [(s, "b05") for s in frames["b05_train"]]
            + [(s, "b06") for s in frames["b06_train"]]
            + [(s, "neg") for s in frames["neg_train"]]
        ),
        "val": (
            [(s, "b05") for s in frames["b05_val"]]
            + [(s, "b06") for s in frames["b06_val"]]
            + [(s, "neg") for s in frames["neg_val"]]
        ),
    }

    for split, items in splits.items():
        for stem, group in items:
            bgr = cv2.imread(os.path.join(img_dir, f"bucket_test_{stem}.jpg"))
            dep = cv2.imread(os.path.join(dep_dir, f"bucket_test_{stem}.png"), cv2.IMREAD_UNCHANGED)
            boxes = []
            if group != "neg":
                floor_mm = fit_floor_plane_invz(bgr, dep, al_cfg.floor_fit)
                if floor_mm is not None:
                    if group == "b05":
                        bkt = find_bucket_on_floor(bgr, dep, floor_mm, al_cfg.bucket_floor)
                        if bkt:
                            boxes.append((0, bkt))
                    elif group == "b06":
                        ball = find_blue_ball_on_floor(bgr, dep, floor_mm, al_cfg.blue_ball)
                        if ball:
                            boxes.append((1, ball))
                        bkt = find_bucket_on_floor(bgr, dep, floor_mm, al_cfg.bucket_floor, ball_box=ball)
                        if bkt:
                            boxes.append((0, bkt))

            h, w = bgr.shape[:2]
            out_name = f"bucket_test_{stem}"
            cv2.imwrite(
                os.path.join(v2_root, "images", split, f"{out_name}.jpg"),
                bgr,
                [cv2.IMWRITE_JPEG_QUALITY, al_cfg.jpeg_quality],
            )
            lines = [to_yolo_line(cid, box, w, h) for cid, box in boxes]
            with open(os.path.join(v2_root, "labels", split, f"{out_name}.txt"), "w", encoding="utf-8") as f:
                f.write("\n".join(lines) + ("\n" if lines else ""))
        print(f"[{split}] 新規 {len(items)} 枚を書き出しました")

    names_yaml = "\n".join(f"  {k}: {v}" for k, v in sorted(al_cfg.class_names.items()))
    with open(os.path.join(v2_root, "data.yaml"), "w", encoding="utf-8") as f:
        f.write(
            f"path: {v2_root}\n"
            f"train: images/train\n"
            f"val: images/val\n\n"
            f"nc: {len(al_cfg.class_names)}\n"
            f"names:\n{names_yaml}\n"
        )
    print(f"保存完了: {v2_root}/data.yaml")


if __name__ == "__main__":
    main()
