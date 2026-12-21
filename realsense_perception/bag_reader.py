"""MCAP rosbag から同期済み RGB + Aligned Depth フレームペアを読み込む共通モジュール。"""

from typing import List, Optional, Tuple
import numpy as np

from .config_loader import BagReaderConfig, BagTopicsConfig
from .image_codec import NS_PER_SEC, stamp_ns


def load_paired_bag_frames(
    bag_path: str,
    topics_cfg: BagTopicsConfig,
    bag_cfg: BagReaderConfig,
) -> Tuple[List[Tuple[int, object, object]], Optional[object]]:
    """rosbag を読み込み、先頭の古い残りフレームを除外して最寄り時刻でペアリングする。

    Returns:
        (paired_frames, cam_info)
        paired_frames: (color_stamp_ns, color_msg, depth_msg) のリスト
        cam_info: 最初に見つかった CameraInfo メッセージ（なければ None）
    """
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from sensor_msgs.msg import CameraInfo, Image

    reader = rosbag2_py.SequentialReader()
    reader.open(
        rosbag2_py.StorageOptions(uri=bag_path, storage_id=bag_cfg.storage_id),
        rosbag2_py.ConverterOptions(
            input_serialization_format=bag_cfg.serialization_format,
            output_serialization_format=bag_cfg.serialization_format,
        ),
    )

    colors: List[Tuple[int, object]] = []
    depths: List[Tuple[int, object]] = []
    cam_info = None

    while reader.has_next():
        topic, data, _ = reader.read_next()
        if topic == topics_cfg.color:
            msg = deserialize_message(data, Image)
            colors.append((stamp_ns(msg), msg))
        elif topic == topics_cfg.depth:
            msg = deserialize_message(data, Image)
            depths.append((stamp_ns(msg), msg))
        elif topic == topics_cfg.camera_info and cam_info is None:
            cam_info = deserialize_message(data, CameraInfo)

    if not colors or not depths:
        return [], cam_info

    # 録画直前のバッファ残りフレーム（先頭だけ極端に古い）を自動除外
    stale_gap_ns = int(bag_cfg.stale_leading_gap_s * NS_PER_SEC)
    start_idx = 1 if len(colors) >= 2 and (colors[1][0] - colors[0][0]) > stale_gap_ns else 0

    depths.sort(key=lambda x: x[0])
    depth_stamps = np.array([x[0] for x in depths], dtype=np.int64)
    max_dt_ns = int(bag_cfg.max_pair_dt_ms * 1_000_000)

    paired: List[Tuple[int, object, object]] = []
    for idx in range(start_idx, len(colors)):
        c_ts, msg_c = colors[idx]
        pos = int(np.searchsorted(depth_stamps, c_ts))
        candidates = []
        if pos < len(depths):
            candidates.append(pos)
        if pos > 0:
            candidates.append(pos - 1)
        if not candidates:
            continue

        best_d = min(candidates, key=lambda j: abs(int(depth_stamps[j]) - c_ts))
        if abs(int(depth_stamps[best_d]) - c_ts) <= max_dt_ns:
            paired.append((c_ts, msg_c, depths[best_d][1]))

    return paired, cam_info
