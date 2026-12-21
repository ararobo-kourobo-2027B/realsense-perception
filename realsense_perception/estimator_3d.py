"""深度（Aligned Depth）＋床面投影ハイブリッド 3D 位置推定モジュール。

透明ポリカバケツは RealSense の深度が抜ける・奥の壁へ突き抜けることがあるため、
有効画素率と床面予測との差分で異常値を弾き、必要に応じて床面投影へ自動で切り替えます。
"""

from typing import Dict, Optional, Tuple
import numpy as np

from .config_loader import Depth3DConfig, FixedMountConfig
from .floor_plane import MM_PER_M, project_ray_to_fixed_floor, sample_local_surface_m


def _sample_box_depth_m(
    dep: np.ndarray,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    is_ball: bool,
    cfg: Depth3DConfig,
) -> Tuple[Optional[float], float]:
    """検出枠内 ROI から代表深度 [m] と有効画素率を算出する。"""
    core_ratio = cfg.ball_core_ratio if is_ball else cfg.bucket_core_ratio
    mx = int((x1 - x0) * (1.0 - core_ratio) * 0.5)
    my = int((y1 - y0) * (1.0 - core_ratio) * 0.5)

    rx0 = min(x1 - 1, x0 + mx)
    rx1 = max(rx0 + 1, x1 - mx)
    ry0 = min(y1 - 1, y0 + my)
    ry1 = max(ry0 + 1, y1 - my)
    roi = dep[ry0:ry1, rx0:rx1]
    if roi.size == 0:
        return None, 0.0

    min_mm = int(cfg.min_m * MM_PER_M)
    max_mm = int(cfg.max_m * MM_PER_M)
    valid = roi[(roi >= min_mm) & (roi <= max_mm)]
    valid_ratio = float(valid.size) / float(roi.size)
    if valid.size < cfg.min_valid_pixels:
        return None, valid_ratio

    # ボールは不透明なので中央値、透明バケツは奥の壁を避けて手前側パーセンタイルを採用
    if is_ball:
        return float(np.median(valid)) / MM_PER_M, valid_ratio
    return float(np.percentile(valid, cfg.bucket_percentile)) / MM_PER_M, valid_ratio


def _fuse_depth_and_floor(
    is_ball: bool,
    z_depth_m: Optional[float],
    valid_ratio: float,
    z_floor_m: Optional[float],
    cfg: Depth3DConfig,
) -> Tuple[Optional[float], str]:
    """深度値と床面投影値を比較し、採用する距離 [m] とソース名を返す。"""
    depth_ok = z_depth_m is not None and valid_ratio >= cfg.min_valid_ratio

    if is_ball:
        if depth_ok:
            return z_depth_m, "DEPTH"
        if z_floor_m is not None:
            return z_floor_m, "FLOOR"
        return None, "NONE"

    # 透明バケツ: 深度抜け or 床面予測より奥へ突き抜けている場合は床面投影へ切替
    if depth_ok and (z_floor_m is None or z_depth_m <= z_floor_m + cfg.bucket_pierce_margin_m):
        return z_depth_m, "DEPTH"
    if z_floor_m is not None:
        return z_floor_m, "FLOOR"
    if z_depth_m is not None:
        return z_depth_m, "DEPTH"
    return None, "NONE"


def estimate_box_3d(
    bgr: np.ndarray,
    dep: Optional[np.ndarray],
    box: Tuple[float, float, float, float],
    cls_name: str,
    conf: float,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    cfg: Depth3DConfig,
    mount_cfg: FixedMountConfig,
    floor_mm_map: Optional[np.ndarray] = None,
) -> Dict:
    """1 つの検出枠からロボット目線の 3D 位置 `(fwd_m, left_m, up_m)` を算出する。"""
    h, w = bgr.shape[:2]
    x0 = max(0, min(w - 1, int(round(box[0]))))
    y0 = max(0, min(h - 1, int(round(box[1]))))
    x1 = max(x0 + 1, min(w, int(round(box[2]))))
    y1 = max(y0 + 1, min(h, int(round(box[3]))))

    u_c = 0.5 * (x0 + x1)
    v_c = 0.5 * (y0 + y1)
    v_bot = min(h - 1, y1)
    is_ball = cfg.ball_class_keyword in cls_name

    # 1. 枠内の深度センサー値
    z_depth_m: Optional[float] = None
    valid_ratio = 0.0
    if dep is not None:
        z_depth_m, valid_ratio = _sample_box_depth_m(dep, x0, y0, x1, y1, is_ball, cfg)

    # 2. 床面投影によるバックアップ距離（固定カメラ → 自動床平面 → 足元近傍の順）
    z_floor_m: Optional[float] = None
    if mount_cfg.height_m > 0.0:
        z_floor_m = project_ray_to_fixed_floor(u_c, v_bot, fx, fy, cx, cy, mount_cfg)
    elif floor_mm_map is not None:
        fval = float(floor_mm_map[min(h - 1, int(round(v_bot))), min(w - 1, int(round(u_c)))])
        if np.isfinite(fval) and cfg.floor_map_min_mm <= fval <= cfg.floor_map_max_mm:
            z_floor_m = fval / MM_PER_M

    if z_floor_m is None and dep is not None:
        z_floor_m = sample_local_surface_m(dep, x0, x1, y1, cfg.local_floor)

    # 3. 深度＋床面投影ハイブリッド選択
    z_final, source = _fuse_depth_and_floor(is_ball, z_depth_m, valid_ratio, z_floor_m, cfg)

    # 4. ROS REP-103 基準の前後・左右・上下 [m] へ変換（前=+fwd, 左=+left, 上=+up）
    if z_final is not None:
        fwd_m = z_final
        left_m = -((u_c - cx) * z_final) / fx
        up_m = -((v_c - cy) * z_final) / fy
        dist_m = float(np.sqrt(fwd_m * fwd_m + left_m * left_m + up_m * up_m))
    else:
        fwd_m = left_m = up_m = dist_m = None

    return {
        "class": cls_name,
        "conf": round(float(conf), 3),
        "bbox": [x0, y0, x1, y1],
        "dist_m": round(dist_m, 3) if dist_m is not None else None,
        "fwd_m": round(fwd_m, 3) if fwd_m is not None else None,
        "left_m": round(left_m, 3) if left_m is not None else None,
        "up_m": round(up_m, 3) if up_m is not None else None,
        "source": source,
        "valid_ratio": round(valid_ratio, 3),
        "z_depth_m": round(z_depth_m, 3) if z_depth_m is not None else None,
        "z_floor_m": round(z_floor_m, 3) if z_floor_m is not None else None,
    }
