"""Build the yolo_v2 dataset from extracted RealSense RGB + Depth pairs (floor-plane subtraction)."""

import glob
import os
import shutil
import cv2
import numpy as np

ROOT = os.environ.get("REALSENSE_DATASETS", os.path.join(os.path.expanduser("~"), "realsense_datasets"))
V1_ROOT = os.path.join(ROOT, "yolo_v1")
V2_ROOT = os.path.join(ROOT, "yolo_v2")
IMG_DIR = os.path.join(ROOT, "images")
DEP_DIR = os.path.join(ROOT, "depth")
PREV_DIR = os.path.join(ROOT, "previews")

# Curated frames from bucket_test_05 (floor, transparent bucket only)
B05_TRAIN = [
    "05_0020", "05_0025", "05_0026", "05_0027", "05_0028", "05_0030",
    "05_0046",
    "05_0053", "05_0054", "05_0055", "05_0056",
    "05_0063", "05_0064", "05_0065", "05_0066", "05_0067",
    "05_0089", "05_0091", "05_0093", "05_0094", "05_0095", "05_0096",
    "05_0100", "05_0102", "05_0103", "05_0104",
]
B05_VAL = [
    "05_0031",
    "05_0048",
    "05_0057",
    "05_0068", "05_0069",
    "05_0105", "05_0106",
]

# Curated frames from bucket_test_06 (floor, blue ball inside transparent bucket)
B06_TRAIN = [
    "06_0001", "06_0003", "06_0005", "06_0007", "06_0009", "06_0011", "06_0012", "06_0013",
    "06_0017", "06_0019", "06_0020", "06_0021", "06_0022",
    "06_0032", "06_0033", "06_0034", "06_0035",
    "06_0045", "06_0046", "06_0047", "06_0048",
    "06_0064", "06_0065", "06_0066", "06_0072",
]
B06_VAL = [
    "06_0015", "06_0016",
    "06_0024", "06_0025",
    "06_0036",
    "06_0049", "06_0050",
    "06_0073",
]

# Clean hard-negative frames (no bucket, no ball; includes blue tarp/crates)
NEW_NEG_TRAIN = [
    "05_0014", "05_0073", "05_0082", "05_0083", "05_0087",
    "06_0027", "06_0042", "06_0055", "06_0076",
]
NEW_NEG_VAL = [
    "05_0079", "06_0038", "06_0060",
]


def fit_floor_inv_depth(bgr: np.ndarray, dep: np.ndarray):
    h, w = dep.shape
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    green = cv2.inRange(hsv, (42, 22, 40), (92, 160, 200))
    green[: int(h * 0.25), :] = 0
    valid = (green > 0) & (dep > 450) & (dep < 4500)
    ys, xs = np.where(valid)
    if len(xs) < 500:
        return None

    idx = np.linspace(0, len(xs) - 1, min(len(xs), 12000), dtype=int)
    xs_s = xs[idx].astype(np.float64) / w
    ys_s = ys[idx].astype(np.float64) / h
    meas_mm = dep[ys[idx], xs[idx]].astype(np.float64)
    invz = 1000.0 / meas_mm

    A = np.column_stack([xs_s, ys_s, np.ones_like(xs_s)])
    inliers = np.ones(len(invz), dtype=bool)
    coef = None
    for _ in range(4):
        if inliers.sum() < 200:
            break
        coef, _, _, _ = np.linalg.lstsq(A[inliers], invz[inliers], rcond=None)
        pred_mm = 1000.0 / np.clip(A @ coef, 1e-4, 10.0)
        inliers = np.abs(meas_mm - pred_mm) < 75.0

    if coef is None:
        return None

    ug, vg = np.meshgrid(np.arange(w, dtype=np.float64) / w, np.arange(h, dtype=np.float64) / h)
    pred_inv = coef[0] * ug + coef[1] * vg + coef[2]
    return np.where(pred_inv > 0.15, 1000.0 / np.maximum(pred_inv, 0.15), 9999.0)


def find_blue_ball_on_floor(bgr: np.ndarray, dep: np.ndarray, floor_mm: np.ndarray):
    h, w = bgr.shape[:2]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    bmask = cv2.inRange(hsv, (88, 100, 45), (118, 255, 255))
    above_floor = (dep > 200) & (dep < floor_mm - 55.0)
    ball_mask = ((bmask > 0) & above_floor).astype(np.uint8) * 255
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    ball_mask = cv2.morphologyEx(ball_mask, cv2.MORPH_OPEN, k_open)
    ball_mask = cv2.morphologyEx(ball_mask, cv2.MORPH_CLOSE, k_close)

    cnts, _ = cv2.findContours(ball_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best = None
    best_score = 0.0
    for c in cnts:
        area = cv2.contourArea(c)
        if area < 200:
            continue
        bx, by, bw, bh = cv2.boundingRect(c)
        if by < int(h * 0.14) or bx <= 8 or (bx + bw) >= w - 8 or bw > 220 or bh > 220:
            continue
        aspect = min(bw, bh) / max(bw, bh)
        if aspect < 0.62:
            continue
        extent = area / max(1.0, bw * bh)
        if extent < 0.48:
            continue
        mask_c = np.zeros((h, w), dtype=np.uint8)
        cv2.drawContours(mask_c, [c], -1, 255, -1)
        med_h = float(np.median(hsv[:, :, 0][mask_c > 0]))
        hue_bonus = 1.3 if 92 <= med_h <= 107 else 0.7
        score = area * extent * aspect * hue_bonus
        if score > best_score:
            best_score = score
            best = (bx, by, bx + bw, by + bh)
    return best


def find_bucket_on_floor(bgr: np.ndarray, dep: np.ndarray, floor_mm: np.ndarray, ball_box=None):
    h, w = bgr.shape[:2]
    closer = (dep > 200) & (dep < floor_mm - 75.0) & (floor_mm < 4200.0)
    dropout = (dep == 0) & (floor_mm < 4000.0) & (floor_mm > 350.0)
    mask = (closer | dropout).astype(np.uint8) * 255

    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    green_floor = cv2.inRange(hsv, (42, 22, 40), (92, 160, 200))
    blue_tarp = cv2.inRange(hsv, (100, 110, 40), (130, 255, 255))
    floor_rows = np.where((green_floor > 0).mean(axis=1) > 0.20)[0]
    y_horizon = int(floor_rows[0]) if len(floor_rows) > 0 else int(h * 0.30)
    mask[: max(0, y_horizon - 130), :] = 0

    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k_open)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close)
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if ball_box is not None:
        bl, bt, br, bb = ball_box
        bcx, bcy = (bl + br) * 0.5, (bt + bb) * 0.5
        best = None
        best_area = 0.0
        for c in cnts:
            area = cv2.contourArea(c)
            if area < 800:
                continue
            bx, by, bw, bh = cv2.boundingRect(c)
            if bx - 15 <= bcx <= bx + bw + 15 and by - 25 <= bcy <= by + bh + 15 and area > best_area:
                best_area = area
                best = (bx, by, bx + bw, by + bh)
        bw_b, bh_b = br - bl, bb - bt
        if best is None:
            return (
                max(0, int(bl - bw_b * 0.28)),
                max(0, int(bt - bh_b * 0.55)),
                min(w - 1, int(br + bw_b * 0.28)),
                min(h - 1, int(bb + bh_b * 0.22)),
            )
        bx0, by0, bx1, by1 = best
        max_w, max_h = bw_b * 1.9, bh_b * 2.1
        if (bx1 - bx0) > max_w:
            cx = (bl + br) * 0.5
            bx0, bx1 = max(bx0, int(cx - max_w * 0.5)), min(bx1, int(cx + max_w * 0.5))
        if (by1 - by0) > max_h:
            by0, by1 = max(by0, int(bb - max_h * 0.90)), min(by1, int(bb + bh_b * 0.30))
        bx0 = min(bx0, max(0, int(bl - bw_b * 0.14)))
        bx1 = max(bx1, min(w - 1, int(br + bw_b * 0.14)))
        by0 = min(by0, max(0, int(bt - bh_b * 0.42)))
        by1 = max(by1, min(h - 1, int(bb + bh_b * 0.12)))
        return (max(0, bx0 - 2), max(0, by0 - 2), min(w - 1, bx1 + 2), min(h - 1, by1 + 2))

    best = None
    best_score = 0.0
    for c in cnts:
        area = cv2.contourArea(c)
        if area < 900:
            continue
        bx, by, bw, bh = cv2.boundingRect(c)
        if bw > 260 or bh > 280 or bx <= 6 or (bx + bw) >= w - 6:
            continue
        if float((blue_tarp[by : by + bh, bx : bx + bw] > 0).mean()) > 0.25:
            continue
        if bw / max(1.0, bh) > 1.55 or bh / max(1.0, bw) > 1.75:
            continue
        bot_band = green_floor[min(h - 1, by + bh - 8) : min(h, by + bh + 18), max(0, bx - 10) : min(w, bx + bw + 10)]
        floor_support = float((bot_band > 0).mean()) if bot_band.size else 0.0
        if floor_support < 0.25:
            continue
        cx_norm = (bx + bw * 0.5) / w
        center_bonus = 1.0 - 0.5 * abs(cx_norm - 0.52)
        score = area * (0.4 + floor_support) * (0.4 + (by + bh * 0.5) / h) * center_bonus
        if score > best_score:
            best_score = score
            best = (bx, by, bx + bw, by + bh)

    if best is None:
        return None
    bx0, by0, bx1, by1 = best
    return (max(0, bx0 - 3), max(0, by0 - 3), min(w - 1, bx1 + 3), min(h - 1, by1 + 3))


def to_yolo(cls_id, box, w, h):
    x0, y0, x1, y1 = [max(0.0, min(float(lim), float(v))) for v, lim in zip(box, (w, h, w, h))]
    return f"{cls_id} {(x0 + x1) * 0.5 / w:.6f} {(y0 + y1) * 0.5 / h:.6f} {(x1 - x0) / w:.6f} {(y1 - y0) / h:.6f}"


def main():
    os.makedirs(PREV_DIR, exist_ok=True)
    if os.path.isdir(V2_ROOT):
        shutil.rmtree(V2_ROOT)
    for split in ("train", "val"):
        os.makedirs(os.path.join(V2_ROOT, "images", split), exist_ok=True)
        os.makedirs(os.path.join(V2_ROOT, "labels", split), exist_ok=True)

    # Copy yolo_v1 if present
    if os.path.isdir(V1_ROOT):
        for split in ("train", "val"):
            for p in sorted(glob.glob(os.path.join(V1_ROOT, "images", split, "*.jpg"))):
                name = os.path.basename(p)
                stem = os.path.splitext(name)[0]
                shutil.copy2(p, os.path.join(V2_ROOT, "images", split, name))
                shutil.copy2(
                    os.path.join(V1_ROOT, "labels", split, f"{stem}.txt"),
                    os.path.join(V2_ROOT, "labels", split, f"{stem}.txt"),
                )

    splits = {
        "train": [(s, "b05") for s in B05_TRAIN] + [(s, "b06") for s in B06_TRAIN] + [(s, "neg") for s in NEW_NEG_TRAIN],
        "val": [(s, "b05") for s in B05_VAL] + [(s, "b06") for s in B06_VAL] + [(s, "neg") for s in NEW_NEG_VAL],
    }

    for split, items in splits.items():
        for stem, group in items:
            bgr = cv2.imread(os.path.join(IMG_DIR, f"bucket_test_{stem}.jpg"))
            dep = cv2.imread(os.path.join(DEP_DIR, f"bucket_test_{stem}.png"), cv2.IMREAD_UNCHANGED)
            boxes = []
            if group != "neg":
                floor_mm = fit_floor_inv_depth(bgr, dep)
                if floor_mm is not None:
                    if group == "b05":
                        bkt = find_bucket_on_floor(bgr, dep, floor_mm)
                        if bkt:
                            boxes.append((0, bkt))
                    elif group == "b06":
                        ball = find_blue_ball_on_floor(bgr, dep, floor_mm)
                        if ball:
                            boxes.append((1, ball))
                        bkt = find_bucket_on_floor(bgr, dep, floor_mm, ball_box=ball)
                        if bkt:
                            boxes.append((0, bkt))
            h, w = bgr.shape[:2]
            out_name = f"bucket_test_{stem}"
            cv2.imwrite(os.path.join(V2_ROOT, "images", split, f"{out_name}.jpg"), bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
            lines = [to_yolo(c, b, w, h) for c, b in boxes]
            with open(os.path.join(V2_ROOT, "labels", split, f"{out_name}.txt"), "w", encoding="utf-8") as f:
                f.write("\n".join(lines) + ("\n" if lines else ""))
        print(f"[{split}] wrote {len(items)} new items")

    with open(os.path.join(V2_ROOT, "data.yaml"), "w", encoding="utf-8") as f:
        f.write(
            f"path: {V2_ROOT}\n"
            f"train: images/train\n"
            f"val: images/val\n\n"
            f"nc: 2\n"
            f"names:\n"
            f"  0: bucket\n"
            f"  1: blue_ball\n"
        )
    print(f"Saved {V2_ROOT}/data.yaml")


if __name__ == "__main__":
    main()
