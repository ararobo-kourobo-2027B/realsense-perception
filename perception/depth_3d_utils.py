"""Pure-NumPy RealSense decoding and hybrid Depth + Floor-Projection 3D utilities."""

from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np


def decode_color(msg) -> np.ndarray:
    """Decode sensor_msgs/msg/Image (rgb8/bgr8) to BGR uint8 ndarray without cv_bridge."""
    arr = np.frombuffer(msg.data, dtype=np.uint8)
    row_view = arr.reshape(msg.height, msg.step)[:, : msg.width * 3]
    img = row_view.reshape(msg.height, msg.width, 3)
    if msg.encoding == "rgb8":
        return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    if msg.encoding == "bgr8":
        return img.copy()
    raise ValueError(f"Unsupported color encoding: {msg.encoding}")


def decode_depth(msg) -> np.ndarray:
    """Decode sensor_msgs/msg/Image (16UC1/mono16, mm) to uint16 ndarray without cv_bridge."""
    if msg.encoding not in ("16UC1", "mono16"):
        raise ValueError(f"Unsupported depth encoding: {msg.encoding}")
    raw = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.step)
    return raw[:, : msg.width * 2].view(np.uint16).reshape(msg.height, msg.width).copy()


def stamp_ns(msg) -> int:
    return int(msg.header.stamp.sec) * 1_000_000_000 + int(msg.header.stamp.nanosec)


def fit_floor_plane_invz(bgr: np.ndarray, dep: np.ndarray) -> Optional[np.ndarray]:
    """Fit exact pinhole plane 1/Z = a*u + b*v + c on green floor pixels. Returns floor_mm (H, W) or None."""
    h, w = dep.shape
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    green = cv2.inRange(hsv, (42, 22, 40), (92, 160, 200))
    green[: int(h * 0.25), :] = 0
    valid = (green > 0) & (dep > 450) & (dep < 4500)
    ys, xs = np.where(valid)
    if len(xs) < 600:
        return None

    # Downsample for real-time speed (~1-2 ms)
    n_sample = min(len(xs), 4000)
    idx = np.linspace(0, len(xs) - 1, n_sample, dtype=int)
    xs_s = xs[idx].astype(np.float64) / w
    ys_s = ys[idx].astype(np.float64) / h
    meas_mm = dep[ys[idx], xs[idx]].astype(np.float64)
    invz = 1000.0 / meas_mm

    A = np.column_stack([xs_s, ys_s, np.ones_like(xs_s)])
    inliers = np.ones(n_sample, dtype=bool)
    coef = None
    for _ in range(3):
        if inliers.sum() < 250:
            break
        coef, _, _, _ = np.linalg.lstsq(A[inliers], invz[inliers], rcond=None)
        pred_inv = A @ coef
        pred_mm = 1000.0 / np.clip(pred_inv, 1e-4, 10.0)
        inliers = np.abs(meas_mm - pred_mm) < 75.0

    if coef is None or inliers.sum() < 250:
        return None

    # Return lightweight (coef, w, h) instead of materializing full map per frame?
    # Full map is tiny (640x480 float32 ~1.2 MB) and fast to index directly.
    ug, vg = np.meshgrid(np.arange(w, dtype=np.float32) / w, np.arange(h, dtype=np.float32) / h)
    pred_inv = coef[0] * ug + coef[1] * vg + coef[2]
    floor_mm = np.where(pred_inv > 0.15, 1000.0 / np.maximum(pred_inv, 0.15), np.nan).astype(np.float32)
    return floor_mm


def project_ray_to_fixed_floor(
    u: float,
    v: float,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    cam_height_m: float,
    cam_pitch_deg: float,
) -> Optional[float]:
    """Return optical Z depth [m] where ray through (u, v) hits the flat floor z=0."""
    theta = np.deg2rad(cam_pitch_deg)
    ry = (v - cy) / fy
    rz = 1.0
    denom = ry * np.cos(theta) + rz * np.sin(theta)
    if denom <= 1e-3:
        return None
    z_m = cam_height_m / denom
    if 0.15 <= z_m <= 6.0:
        return float(z_m)
    return None


def _local_floor_fallback_m(dep: np.ndarray, x0: int, x1: int, y1: int) -> Optional[float]:
    """Sample valid supporting surface depth just beneath the bbox bottom (e.g., wooden desk)."""
    h, w = dep.shape
    sx0 = max(0, x0)
    sx1 = min(w, x1)
    sy0 = min(h - 1, max(0, y1 + 2))
    sy1 = min(h, y1 + 18)
    if sy1 <= sy0 or sx1 <= sx0:
        return None
    patch = dep[sy0:sy1, sx0:sx1]
    valid = patch[(patch >= 200) & (patch <= 3800)]
    if valid.size < 20:
        return None
    return float(np.median(valid)) / 1000.0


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
    floor_mm_map: Optional[np.ndarray] = None,
    cam_height_m: Optional[float] = None,
    cam_pitch_deg: Optional[float] = None,
    depth_min_m: float = 0.20,
    depth_max_m: float = 3.50,
) -> Dict:
    """Estimate 3D position using hybrid Depth + Floor-Projection fusion."""
    h, w = bgr.shape[:2]
    x0 = max(0, min(w - 1, int(round(box[0]))))
    y0 = max(0, min(h - 1, int(round(box[1]))))
    x1 = max(x0 + 1, min(w, int(round(box[2]))))
    y1 = max(y0 + 1, min(h, int(round(box[3]))))
    bw = x1 - x0
    bh = y1 - y0
    u_c = 0.5 * (x0 + x1)
    v_c = 0.5 * (y0 + y1)
    v_bot = min(h - 1, y1)

    z_depth_m: Optional[float] = None
    valid_ratio = 0.0

    if dep is not None:
        # Core ROI: tight center for opaque ball; broader lower-percentile for transparent bucket
        frac = 0.40 if cls_name == "blue_ball" else 0.70
        mx = int(bw * (1.0 - frac) * 0.5)
        my = int(bh * (1.0 - frac) * 0.5)
        rx0 = min(x1 - 1, x0 + mx)
        rx1 = max(rx0 + 1, x1 - mx)
        ry0 = min(y1 - 1, y0 + my)
        ry1 = max(ry0 + 1, y1 - my)
        roi = dep[ry0:ry1, rx0:rx1]
        if roi.size > 0:
            min_mm = int(depth_min_m * 1000)
            max_mm = int(depth_max_m * 1000)
            valid = roi[(roi >= min_mm) & (roi <= max_mm)]
            valid_ratio = float(valid.size) / float(roi.size)
            if valid.size >= 10:
                if cls_name == "blue_ball":
                    z_depth_m = float(np.median(valid)) / 1000.0
                else:
                    # 25th percentile prefers the front bucket wall/rim over background seen through it
                    z_depth_m = float(np.percentile(valid, 25)) / 1000.0

    # Floor projection depth estimate at bottom-center
    z_floor_m: Optional[float] = None
    if cam_height_m is not None and cam_height_m > 0.0 and cam_pitch_deg is not None:
        z_floor_m = project_ray_to_fixed_floor(u_c, v_bot, fx, fy, cx, cy, cam_height_m, cam_pitch_deg)
    elif floor_mm_map is not None:
        uc_i = max(0, min(w - 1, int(round(u_c))))
        vb_i = max(0, min(h - 1, int(round(v_bot))))
        fval = float(floor_mm_map[vb_i, uc_i])
        if np.isfinite(fval) and 200.0 <= fval <= 5000.0:
            z_floor_m = fval / 1000.0

    if z_floor_m is None and dep is not None:
        z_floor_m = _local_floor_fallback_m(dep, x0, x1, y1)

    # Hybrid fusion decision
    z_final: Optional[float] = None
    source = "NONE"

    if cls_name == "blue_ball":
        if z_depth_m is not None and valid_ratio >= 0.15:
            z_final = z_depth_m
            source = "DEPTH"
        elif z_floor_m is not None:
            z_final = z_floor_m
            source = "FLOOR"
    else:
        # Transparent bucket: reject sparse depth or depth that pierces through to background
        depth_ok = z_depth_m is not None and valid_ratio >= 0.15
        if depth_ok and (z_floor_m is None or z_depth_m <= z_floor_m + 0.35):
            z_final = z_depth_m
            source = "DEPTH"
        elif z_floor_m is not None:
            z_final = z_floor_m
            source = "FLOOR"
        elif z_depth_m is not None:
            z_final = z_depth_m
            source = "DEPTH"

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


def draw_overlay(bgr: np.ndarray, dets: List[Dict], fps_text: str = "") -> np.ndarray:
    """Draw detections with distance, (fwd, left), and [DEPTH]/[FLOOR] badges."""
    vis = bgr.copy()
    cls_colors = {
        "bucket": (0, 230, 0),
        "blue_ball": (255, 200, 0),
    }
    src_colors = {
        "DEPTH": (0, 220, 0),
        "FLOOR": (0, 165, 255),
        "NONE": (0, 0, 255),
    }

    for d in dets:
        x0, y0, x1, y1 = d["bbox"]
        c = cls_colors.get(d["class"], (255, 255, 0))
        cv2.rectangle(vis, (x0, y0), (x1, y1), c, 2)

        src = d["source"]
        if d["fwd_m"] is not None:
            line1 = f"{d['class']} {d['conf']:.2f} [{src}]"
            line2 = f"fwd={d['fwd_m']:.2f}m L={d['left_m']:+.2f}m"
        else:
            line1 = f"{d['class']} {d['conf']:.2f} [NONE]"
            line2 = "dist=N/A"

        ty = max(32, y0 - 6)
        (tw1, th1), _ = cv2.getTextSize(line1, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
        (tw2, th2), _ = cv2.getTextSize(line2, cv2.FONT_HERSHEY_SIMPLEX, 0.46, 1)
        bw_lbl = max(tw1, tw2) + 8
        cv2.rectangle(vis, (x0, ty - th1 - th2 - 10), (x0 + bw_lbl, ty + 2), (20, 20, 20), -1)
        cv2.putText(vis, line1, (x0 + 4, ty - th2 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.48, src_colors[src], 1, cv2.LINE_AA)
        cv2.putText(vis, line2, (x0 + 4, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (240, 240, 240), 1, cv2.LINE_AA)

    if fps_text:
        cv2.rectangle(vis, (6, 6), (250, 30), (0, 0, 0), -1)
        cv2.putText(vis, fps_text, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1, cv2.LINE_AA)
    return vis
