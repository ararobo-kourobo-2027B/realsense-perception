"""YAML 設定ファイルの読み込み・型付きデータクラス定義・パス解決ヘルパー。"""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import yaml

PACKAGE_NAME = "realsense_perception"


def get_package_root() -> Path:
    """パッケージのデータルートディレクトリを返す。

    `colcon build` 後は share/realsense_perception を返し、
    リポジトリから直接スクリプト実行した場合はリポジトリルートを返します。
    """
    try:
        from ament_index_python.packages import get_package_share_directory

        share_dir = Path(get_package_share_directory(PACKAGE_NAME))
        if (share_dir / "config").is_dir():
            return share_dir
    except Exception:
        pass
    return Path(__file__).resolve().parent.parent


def resolve_asset_path(path_str: str) -> str:
    """相対パスをパッケージルート基準の絶対パスへ解決する。"""
    p = Path(path_str).expanduser()
    if p.is_absolute():
        return str(p)
    return str(get_package_root() / p)


def _read_yaml(path: str) -> dict:
    """UTF-8 で YAML ファイルを読み込んで辞書として返す。"""
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"YAML のルート要素は辞書である必要があります: {path}")
    return data


def _as_tuple3(values) -> Tuple[int, int, int]:
    return (int(values[0]), int(values[1]), int(values[2]))


def _as_rgba(values) -> Tuple[float, float, float, float]:
    return (float(values[0]), float(values[1]), float(values[2]), float(values[3]))


# ------------------------------------------------------------------------------
# perception.yaml 用の設定データクラス群
# ------------------------------------------------------------------------------


@dataclass(frozen=True)
class TopicsConfig:
    color: str
    depth: str
    camera_info: str
    output_json: str
    output_markers: str
    output_debug_image_raw: str
    output_debug_image: str


@dataclass(frozen=True)
class RosConfig:
    node_name: str
    default_frame_id: str
    qos_reliable: bool
    sub_queue_depth: int
    pub_queue_depth: int
    debug_queue_depth: int
    fps_ema_alpha: float


@dataclass(frozen=True)
class RealSenseCameraConfig:
    enable: bool
    color_profile: str
    depth_profile: str
    align_depth: bool
    enable_sync: bool
    enable_pointcloud: bool


@dataclass(frozen=True)
class ModelConfig:
    weights_path: str
    conf_thresh: float
    use_cpu: bool
    imgsz: int
    cpu_imgsz: int
    device: str
    warmup_width: int
    warmup_height: int


@dataclass(frozen=True)
class FixedMountConfig:
    height_m: float
    pitch_deg: float
    min_ray_denom: float
    min_z_m: float
    max_z_m: float


@dataclass(frozen=True)
class CameraConfig:
    fallback_focal_px: float
    fixed_mount: FixedMountConfig


@dataclass(frozen=True)
class FloorFitConfig:
    hsv_low: Tuple[int, int, int]
    hsv_high: Tuple[int, int, int]
    ignore_top_ratio: float
    min_depth_mm: int
    max_depth_mm: int
    min_pixels: int
    max_samples: int
    min_inliers: int
    inlier_error_mm: float
    iterations: int
    min_inv_z: float


@dataclass(frozen=True)
class LocalFloorConfig:
    offset_top_px: int
    offset_bottom_px: int
    min_mm: int
    max_mm: int
    min_pixels: int


@dataclass(frozen=True)
class Depth3DConfig:
    min_m: float
    max_m: float
    min_valid_pixels: int
    min_valid_ratio: float
    bucket_pierce_margin_m: float
    floor_map_min_mm: float
    floor_map_max_mm: float
    ball_class_keyword: str
    ball_core_ratio: float
    bucket_core_ratio: float
    bucket_percentile: float
    local_floor: LocalFloorConfig


@dataclass(frozen=True)
class MarkerConfig:
    object_ns: str
    text_ns: str
    ball_diameter_m: float
    bucket_diameter_m: float
    bucket_height_m: float
    text_offset_y_m: float
    text_height_m: float
    ball_rgba: Tuple[float, float, float, float]
    bucket_rgba: Tuple[float, float, float, float]
    text_rgba: Tuple[float, float, float, float]


@dataclass(frozen=True)
class VisualizationConfig:
    jpeg_quality: int
    box_thickness: int
    font_scale_title: float
    font_scale_detail: float
    font_scale_fps: float
    fps_box_size: Tuple[int, int]
    label_bg_bgr: Tuple[int, int, int]
    detail_text_bgr: Tuple[int, int, int]
    fps_text_bgr: Tuple[int, int, int]
    class_colors_bgr: Dict[str, Tuple[int, int, int]]
    default_class_color_bgr: Tuple[int, int, int]
    source_colors_bgr: Dict[str, Tuple[int, int, int]]
    marker: MarkerConfig


@dataclass(frozen=True)
class PerceptionConfig:
    topics: TopicsConfig
    ros: RosConfig
    realsense_camera: RealSenseCameraConfig
    model: ModelConfig
    camera: CameraConfig
    floor_fit: FloorFitConfig
    depth_3d: Depth3DConfig
    visualization: VisualizationConfig


def _build_floor_fit(raw: dict) -> FloorFitConfig:
    return FloorFitConfig(
        hsv_low=_as_tuple3(raw["hsv_low"]),
        hsv_high=_as_tuple3(raw["hsv_high"]),
        ignore_top_ratio=float(raw["ignore_top_ratio"]),
        min_depth_mm=int(raw["min_depth_mm"]),
        max_depth_mm=int(raw["max_depth_mm"]),
        min_pixels=int(raw["min_pixels"]),
        max_samples=int(raw["max_samples"]),
        min_inliers=int(raw["min_inliers"]),
        inlier_error_mm=float(raw["inlier_error_mm"]),
        iterations=int(raw["iterations"]),
        min_inv_z=float(raw["min_inv_z"]),
    )


def load_perception_config(config_path: Optional[str] = None) -> PerceptionConfig:
    """`config/perception.yaml` を読み込み `PerceptionConfig` を返す。"""
    resolved = resolve_asset_path(config_path or "config/perception.yaml")
    raw = _read_yaml(resolved)

    t = raw["topics"]
    r = raw["ros"]
    rc = raw["realsense_camera"]
    m = raw["model"]
    cam = raw["camera"]
    fm = cam["fixed_mount"]
    d3 = raw["depth_3d"]
    lf = d3["local_floor"]
    v = raw["visualization"]
    mk = v["marker"]

    output_debug_image = str(t["output_debug_image"])
    default_raw = (
        output_debug_image[: -len("/compressed")]
        if output_debug_image.endswith("/compressed")
        else f"{output_debug_image}_raw"
    )
    output_debug_image_raw = str(t.get("output_debug_image_raw", default_raw))

    return PerceptionConfig(
        topics=TopicsConfig(
            color=str(t["color"]),
            depth=str(t["depth"]),
            camera_info=str(t["camera_info"]),
            output_json=str(t["output_json"]),
            output_markers=str(t["output_markers"]),
            output_debug_image_raw=output_debug_image_raw,
            output_debug_image=output_debug_image,
        ),
        ros=RosConfig(
            node_name=str(r["node_name"]),
            default_frame_id=str(r["default_frame_id"]),
            qos_reliable=bool(r["qos_reliable"]),
            sub_queue_depth=int(r["sub_queue_depth"]),
            pub_queue_depth=int(r["pub_queue_depth"]),
            debug_queue_depth=int(r["debug_queue_depth"]),
            fps_ema_alpha=float(r["fps_ema_alpha"]),
        ),
        realsense_camera=RealSenseCameraConfig(
            enable=bool(rc.get("enable", True)),
            color_profile=str(rc["color_profile"]),
            depth_profile=str(rc["depth_profile"]),
            align_depth=bool(rc["align_depth"]),
            enable_sync=bool(rc["enable_sync"]),
            enable_pointcloud=bool(rc["enable_pointcloud"]),
        ),
        model=ModelConfig(
            weights_path=resolve_asset_path(str(m["weights_path"])),
            conf_thresh=float(m["conf_thresh"]),
            use_cpu=bool(m.get("use_cpu", False)),
            imgsz=int(m["imgsz"]),
            cpu_imgsz=int(m.get("cpu_imgsz", m["imgsz"])),
            device=str(m["device"]),
            warmup_width=int(m["warmup_width"]),
            warmup_height=int(m["warmup_height"]),
        ),
        camera=CameraConfig(
            fallback_focal_px=float(cam["fallback_focal_px"]),
            fixed_mount=FixedMountConfig(
                height_m=float(fm["height_m"]),
                pitch_deg=float(fm["pitch_deg"]),
                min_ray_denom=float(fm["min_ray_denom"]),
                min_z_m=float(fm["min_z_m"]),
                max_z_m=float(fm["max_z_m"]),
            ),
        ),
        floor_fit=_build_floor_fit(raw["floor_fit"]),
        depth_3d=Depth3DConfig(
            min_m=float(d3["min_m"]),
            max_m=float(d3["max_m"]),
            min_valid_pixels=int(d3["min_valid_pixels"]),
            min_valid_ratio=float(d3["min_valid_ratio"]),
            bucket_pierce_margin_m=float(d3["bucket_pierce_margin_m"]),
            floor_map_min_mm=float(d3["floor_map_min_mm"]),
            floor_map_max_mm=float(d3["floor_map_max_mm"]),
            ball_class_keyword=str(d3["ball_class_keyword"]),
            ball_core_ratio=float(d3["ball_core_ratio"]),
            bucket_core_ratio=float(d3["bucket_core_ratio"]),
            bucket_percentile=float(d3["bucket_percentile"]),
            local_floor=LocalFloorConfig(
                offset_top_px=int(lf["offset_top_px"]),
                offset_bottom_px=int(lf["offset_bottom_px"]),
                min_mm=int(lf["min_mm"]),
                max_mm=int(lf["max_mm"]),
                min_pixels=int(lf["min_pixels"]),
            ),
        ),
        visualization=VisualizationConfig(
            jpeg_quality=int(v["jpeg_quality"]),
            box_thickness=int(v["box_thickness"]),
            font_scale_title=float(v["font_scale_title"]),
            font_scale_detail=float(v["font_scale_detail"]),
            font_scale_fps=float(v["font_scale_fps"]),
            fps_box_size=(int(v["fps_box_size"][0]), int(v["fps_box_size"][1])),
            label_bg_bgr=_as_tuple3(v["label_bg_bgr"]),
            detail_text_bgr=_as_tuple3(v["detail_text_bgr"]),
            fps_text_bgr=_as_tuple3(v["fps_text_bgr"]),
            class_colors_bgr={k: _as_tuple3(val) for k, val in v["class_colors_bgr"].items()},
            default_class_color_bgr=_as_tuple3(v["default_class_color_bgr"]),
            source_colors_bgr={k: _as_tuple3(val) for k, val in v["source_colors_bgr"].items()},
            marker=MarkerConfig(
                object_ns=str(mk["object_ns"]),
                text_ns=str(mk["text_ns"]),
                ball_diameter_m=float(mk["ball_diameter_m"]),
                bucket_diameter_m=float(mk["bucket_diameter_m"]),
                bucket_height_m=float(mk["bucket_height_m"]),
                text_offset_y_m=float(mk["text_offset_y_m"]),
                text_height_m=float(mk["text_height_m"]),
                ball_rgba=_as_rgba(mk["ball_rgba"]),
                bucket_rgba=_as_rgba(mk["bucket_rgba"]),
                text_rgba=_as_rgba(mk["text_rgba"]),
            ),
        ),
    )


# ------------------------------------------------------------------------------
# dataset_tools.yaml 用の設定データクラス群
# ------------------------------------------------------------------------------


@dataclass(frozen=True)
class BagTopicsConfig:
    color: str
    depth: str
    camera_info: str


@dataclass(frozen=True)
class BagReaderConfig:
    storage_id: str
    serialization_format: str
    max_pair_dt_ms: float
    stale_leading_gap_s: float


@dataclass(frozen=True)
class ExtractConfig:
    default_windows: int
    blur_threshold: float
    dark_threshold: float
    jpeg_quality: int


@dataclass(frozen=True)
class EvalConfig:
    default_conf: float
    video_fps: float
    video_codec: str
    grid_tiles_per_bag: int
    grid_tile_width: int
    grid_tile_height: int
    grid_jpeg_quality: int
    grid_floor_quota: int
    grid_depth_quota: int


@dataclass(frozen=True)
class AutoLabelV2Config:
    class_names: Dict[int, str]
    jpeg_quality: int
    curated_frames: Dict[str, List[str]]
    floor_fit: FloorFitConfig
    blue_ball: dict
    bucket_floor: dict


@dataclass(frozen=True)
class DatasetToolsConfig:
    topics: BagTopicsConfig
    bag: BagReaderConfig
    extract: ExtractConfig
    eval: EvalConfig
    auto_label_v2: AutoLabelV2Config


def load_dataset_tools_config(config_path: Optional[str] = None) -> DatasetToolsConfig:
    """`config/dataset_tools.yaml` を読み込み `DatasetToolsConfig` を返す。"""
    resolved = resolve_asset_path(config_path or "config/dataset_tools.yaml")
    raw = _read_yaml(resolved)

    t = raw["topics"]
    b = raw["bag"]
    ex = raw["extract"]
    ev = raw["eval"]
    al = raw["auto_label_v2"]

    return DatasetToolsConfig(
        topics=BagTopicsConfig(
            color=str(t["color"]),
            depth=str(t["depth"]),
            camera_info=str(t["camera_info"]),
        ),
        bag=BagReaderConfig(
            storage_id=str(b["storage_id"]),
            serialization_format=str(b["serialization_format"]),
            max_pair_dt_ms=float(b["max_pair_dt_ms"]),
            stale_leading_gap_s=float(b["stale_leading_gap_s"]),
        ),
        extract=ExtractConfig(
            default_windows=int(ex["default_windows"]),
            blur_threshold=float(ex["blur_threshold"]),
            dark_threshold=float(ex["dark_threshold"]),
            jpeg_quality=int(ex["jpeg_quality"]),
        ),
        eval=EvalConfig(
            default_conf=float(ev["default_conf"]),
            video_fps=float(ev["video_fps"]),
            video_codec=str(ev["video_codec"]),
            grid_tiles_per_bag=int(ev["grid_tiles_per_bag"]),
            grid_tile_width=int(ev["grid_tile_width"]),
            grid_tile_height=int(ev["grid_tile_height"]),
            grid_jpeg_quality=int(ev["grid_jpeg_quality"]),
            grid_floor_quota=int(ev["grid_floor_quota"]),
            grid_depth_quota=int(ev["grid_depth_quota"]),
        ),
        auto_label_v2=AutoLabelV2Config(
            class_names={int(k): str(v) for k, v in al["class_names"].items()},
            jpeg_quality=int(al["jpeg_quality"]),
            curated_frames={k: list(v) for k, v in al["curated_frames"].items()},
            floor_fit=_build_floor_fit(al["floor_fit"]),
            blue_ball=dict(al["blue_ball"]),
            bucket_floor=dict(al["bucket_floor"]),
        ),
    )


def resolve_device(raw_device: str, logger=None):
    """推論デバイス指定（"auto" / "0" / "cpu"）を PyTorch / Ultralytics 用の値に変換する。"""
    import torch

    dev = str(raw_device).strip()
    cuda_ok = torch.cuda.is_available()

    if dev.lower() == "auto":
        return 0 if cuda_ok else "cpu"
    if dev.isdigit():
        if cuda_ok:
            return int(dev)
        if logger is not None:
            logger.warn(f"CUDA が利用できないため device={dev} から cpu へ切り替えます")
        return "cpu"
    return dev


def resolve_inference_target(
    model_cfg: ModelConfig,
    use_cpu: bool = False,
    device_override: str = "",
    imgsz_override: int = -1,
    logger=None,
):
    """use_cpu / device / imgsz の優先順位を解決し、(device, imgsz) を返す。"""
    dev_override = str(device_override).strip()
    if dev_override:
        raw_device = dev_override
    elif use_cpu:
        raw_device = "cpu"
    else:
        raw_device = model_cfg.device

    device = resolve_device(raw_device, logger=logger)
    if int(imgsz_override) > 0:
        imgsz = int(imgsz_override)
    elif device == "cpu":
        imgsz = model_cfg.cpu_imgsz
    else:
        imgsz = model_cfg.imgsz
    return device, imgsz
