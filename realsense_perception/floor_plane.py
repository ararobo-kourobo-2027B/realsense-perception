"""床面平面フィッティングと床面投影（`z = 0` 交点）による距離推定モジュール。"""

from typing import Optional
import cv2
import numpy as np

from .config_loader import FixedMountConfig, FloorFitConfig, LocalFloorConfig

MM_PER_M = 1000.0
MIN_CLIP_INV_Z = 1e-4
MAX_CLIP_INV_Z = 10.0


def fit_floor_plane_invz(
    bgr: np.ndarray,
    dep: np.ndarray,
    cfg: FloorFitConfig,
) -> Optional[np.ndarray]:
    """緑色の床画素からピンホール平面 `1/Z = a*u + b*v + c` を推定する。

    手持ち rosbag のようにカメラの高さ・角度が毎フレーム変わる場合に使用します。

    Returns:
        各画素の推定床深度 [mm] の float32 配列 (H, W)。床が見つからない場合は None。
    """
    h, w = dep.shape
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    green = cv2.inRange(hsv, cfg.hsv_low, cfg.hsv_high)
    green[: int(h * cfg.ignore_top_ratio), :] = 0

    valid = (green > 0) & (dep > cfg.min_depth_mm) & (dep < cfg.max_depth_mm)
    ys, xs = np.where(valid)
    if len(xs) < cfg.min_pixels:
        return None

    # 計算量を抑えるため均等サンプリング
    n_sample = min(len(xs), cfg.max_samples)
    idx = np.linspace(0, len(xs) - 1, n_sample, dtype=int)
    xs_n = xs[idx].astype(np.float64) / w
    ys_n = ys[idx].astype(np.float64) / h
    meas_mm = dep[ys[idx], xs[idx]].astype(np.float64)
    inv_z = MM_PER_M / meas_mm

    design = np.column_stack([xs_n, ys_n, np.ones_like(xs_n)])
    inliers = np.ones(n_sample, dtype=bool)
    coef = None

    # 外れ値（バケツ・人・ブルーシート等）を弾くため反復最小二乗を実行
    for _ in range(cfg.iterations):
        if inliers.sum() < cfg.min_inliers:
            break
        coef, _, _, _ = np.linalg.lstsq(design[inliers], inv_z[inliers], rcond=None)
        pred_inv = design @ coef
        pred_mm = MM_PER_M / np.clip(pred_inv, MIN_CLIP_INV_Z, MAX_CLIP_INV_Z)
        inliers = np.abs(meas_mm - pred_mm) < cfg.inlier_error_mm

    if coef is None or inliers.sum() < cfg.min_inliers:
        return None

    ug, vg = np.meshgrid(np.arange(w, dtype=np.float32) / w, np.arange(h, dtype=np.float32) / h)
    pred_inv_map = coef[0] * ug + coef[1] * vg + coef[2]
    floor_mm = np.where(
        pred_inv_map > cfg.min_inv_z,
        MM_PER_M / np.maximum(pred_inv_map, cfg.min_inv_z),
        np.nan,
    )
    return floor_mm.astype(np.float32)


def project_ray_to_fixed_floor(
    u: float,
    v: float,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    mount_cfg: FixedMountConfig,
) -> Optional[float]:
    """固定搭載カメラから画像座標 (u, v) へ伸ばした光線が床面 z=0 と交わる深度 Z [m] を返す。"""
    theta = np.deg2rad(mount_cfg.pitch_deg)
    ry = (v - cy) / fy
    rz = 1.0
    denom = ry * np.cos(theta) + rz * np.sin(theta)
    if denom <= mount_cfg.min_ray_denom:
        return None

    z_m = mount_cfg.height_m / denom
    if mount_cfg.min_z_m <= z_m <= mount_cfg.max_z_m:
        return float(z_m)
    return None


def sample_local_surface_m(
    dep: np.ndarray,
    x0: int,
    x1: int,
    y1: int,
    cfg: LocalFloorConfig,
) -> Optional[float]:
    """緑床が見えない場面（机上など）で、検出枠の直下から支持面深度 [m] を推定する。"""
    h, w = dep.shape
    sx0 = max(0, x0)
    sx1 = min(w, x1)
    sy0 = min(h - 1, max(0, y1 + cfg.offset_top_px))
    sy1 = min(h, y1 + cfg.offset_bottom_px)
    if sy1 <= sy0 or sx1 <= sx0:
        return None

    patch = dep[sy0:sy1, sx0:sx1]
    valid = patch[(patch >= cfg.min_mm) & (patch <= cfg.max_mm)]
    if valid.size < cfg.min_pixels:
        return None
    return float(np.median(valid)) / MM_PER_M
