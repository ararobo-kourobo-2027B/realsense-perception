"""確認画像への検出枠オーバーレイ描画と RViz2 MarkerArray 生成モジュール。"""

from typing import Dict, List
import cv2
import numpy as np

from .config_loader import MarkerConfig, VisualizationConfig


def draw_overlay(
    bgr: np.ndarray,
    dets: List[Dict],
    vis_cfg: VisualizationConfig,
    fps_text: str = "",
) -> np.ndarray:
    """検出枠・信頼度・前後左右距離・`[DEPTH]`/`[FLOOR]` バッジを描画した画像を返す。"""
    vis = bgr.copy()
    for d in dets:
        x0, y0, x1, y1 = d["bbox"]
        box_color = vis_cfg.class_colors_bgr.get(d["class"], vis_cfg.default_class_color_bgr)
        cv2.rectangle(vis, (x0, y0), (x1, y1), box_color, vis_cfg.box_thickness)

        src = d["source"]
        src_color = vis_cfg.source_colors_bgr.get(src, vis_cfg.detail_text_bgr)
        if d["fwd_m"] is not None:
            line1 = f"{d['class']} {d['conf']:.2f} [{src}]"
            line2 = f"fwd={d['fwd_m']:.2f}m L={d['left_m']:+.2f}m"
        else:
            line1 = f"{d['class']} {d['conf']:.2f} [NONE]"
            line2 = "dist=N/A"

        ty = max(32, y0 - 6)
        (tw1, th1), _ = cv2.getTextSize(line1, cv2.FONT_HERSHEY_SIMPLEX, vis_cfg.font_scale_title, 1)
        (tw2, th2), _ = cv2.getTextSize(line2, cv2.FONT_HERSHEY_SIMPLEX, vis_cfg.font_scale_detail, 1)
        label_w = max(tw1, tw2) + 8
        cv2.rectangle(vis, (x0, ty - th1 - th2 - 10), (x0 + label_w, ty + 2), vis_cfg.label_bg_bgr, -1)
        cv2.putText(
            vis, line1, (x0 + 4, ty - th2 - 5),
            cv2.FONT_HERSHEY_SIMPLEX, vis_cfg.font_scale_title, src_color, 1, cv2.LINE_AA,
        )
        cv2.putText(
            vis, line2, (x0 + 4, ty - 2),
            cv2.FONT_HERSHEY_SIMPLEX, vis_cfg.font_scale_detail, vis_cfg.detail_text_bgr, 1, cv2.LINE_AA,
        )

    if fps_text:
        fw, fh = vis_cfg.fps_box_size
        cv2.rectangle(vis, (6, 6), (fw, fh), (0, 0, 0), -1)
        cv2.putText(
            vis, fps_text, (10, fh - 7),
            cv2.FONT_HERSHEY_SIMPLEX, vis_cfg.font_scale_fps, vis_cfg.fps_text_bgr, 1, cv2.LINE_AA,
        )
    return vis


def build_marker_array(
    dets: List[Dict],
    stamp,
    frame_id: str,
    marker_cfg: MarkerConfig,
    ball_keyword: str = "ball",
):
    """RViz2 表示用の `visualization_msgs/msg/MarkerArray` を生成する。

    カメラ光学座標系（+X 右 / +Y 下 / +Z 前）に合わせて配置します。
    """
    from visualization_msgs.msg import Marker, MarkerArray

    ma = MarkerArray()
    clear_marker = Marker()
    clear_marker.header.stamp = stamp
    clear_marker.header.frame_id = frame_id
    clear_marker.action = Marker.DELETEALL
    ma.markers.append(clear_marker)

    for i, d in enumerate(dets):
        if d["fwd_m"] is None:
            continue

        is_ball = ball_keyword in d["class"]
        obj = Marker()
        obj.header.stamp = stamp
        obj.header.frame_id = frame_id
        obj.ns = marker_cfg.object_ns
        obj.id = i * 2
        obj.type = Marker.SPHERE if is_ball else Marker.CYLINDER
        obj.action = Marker.ADD
        obj.pose.position.x = float(-d["left_m"])
        obj.pose.position.y = float(-d["up_m"])
        obj.pose.position.z = float(d["fwd_m"])
        obj.pose.orientation.w = 1.0

        rgba = marker_cfg.ball_rgba if is_ball else marker_cfg.bucket_rgba
        if is_ball:
            obj.scale.x = obj.scale.y = obj.scale.z = marker_cfg.ball_diameter_m
        else:
            obj.scale.x = obj.scale.y = marker_cfg.bucket_diameter_m
            obj.scale.z = marker_cfg.bucket_height_m
        obj.color.r, obj.color.g, obj.color.b, obj.color.a = rgba
        ma.markers.append(obj)

        text = Marker()
        text.header = obj.header
        text.ns = marker_cfg.text_ns
        text.id = i * 2 + 1
        text.type = Marker.TEXT_VIEW_FACING
        text.action = Marker.ADD
        text.pose.position.x = obj.pose.position.x
        text.pose.position.y = obj.pose.position.y - marker_cfg.text_offset_y_m
        text.pose.position.z = obj.pose.position.z
        text.scale.z = marker_cfg.text_height_m
        (
            text.color.r,
            text.color.g,
            text.color.b,
            text.color.a,
        ) = marker_cfg.text_rgba
        text.text = f"{d['class']} {d['fwd_m']:.2f}m [{d['source']}]"
        ma.markers.append(text)

    return ma
