# realsense-perception

第24回交流ロボコン2027「富士登山」向けの **Intel RealSense D435 + YOLO11n + 深度/床面投影ハイブリッド 3D 物体認識** パッケージです（Ubuntu 24.04 / ROS 2 Jazzy / Jetson Orin Nano 想定）。

- シミュレータ連携先: [ararobo-kourobo-2027B/robot-sim-unity](https://github.com/ararobo-kourobo-2027B/robot-sim-unity)
- 透明ポリカバケツ（`PO-24A`）は RealSense の深度が抜けるため、**YOLO（RGB 推論）＋ Aligned Depth（手前パーセンタイル参照）＋ 床面投影（`z = 0` 交点）フォールバック** のハイブリッド構成を採用しています。

> **データ管理方針**: 生画像・動画・rosbag（`.mcap`）は容量とプライバシー保護のため Git に含めません。

---

## 現在の学習済みモデル（`weights/best.pt`・v2 プロトタイプ）

- **アーキテクチャ**: `YOLO11n`（`5.5 MB`）
- **クラス（2 クラス）**: `0: bucket`（透明バケツ・底の色画用紙なし）、`1: blue_ball`（青ボール）
- **データ数**: 147 枚（`train`: 111 / `val`: 36、負例 24 枚含む）
- **検証スコア（`val` 36 枚 / 44 物体）**:
  - `all`: Precision **`0.994`** / Recall **`1.000`** / `mAP50` **`1.000`** / `mAP50-95` **`0.787`**
  - `bucket`: `mAP50` `1.000` / `mAP50-95` `0.725`
  - `blue_ball`: `mAP50` `1.000` / `mAP50-95` `0.849`
- **処理速度（RTX 3050 Laptop GPU）**: 推論のみ約 `9.4 ms/枚`、YOLO + 3D 推定込み **83〜124 FPS**（オフライン評価時）
- **今後の予定**: 底に赤・青の色画用紙を入れたバケツと赤ボールを追加撮影し、本番 **4 クラス**（`red_bucket`, `blue_bucket`, `red_ball`, `blue_ball`）へ拡張。

---

## ディレクトリ構成

```text
realsense-perception/
├── config/
│   ├── camera_info_d435.json     # 実機 D435 の内部パラメータ（640x480）
│   └── data_v2_template.yaml     # YOLO 学習用 data.yaml テンプレート
├── perception/
│   ├── depth_3d_utils.py         # 純 NumPy Image デコード + 深度/床面投影 3D 推定
│   ├── realsense_yolo_3d_node.py # リアルタイム ROS 2 認識ノード
│   ├── eval_bags_yolo_3d.py      # rosbag 一括評価 & MP4 デモ出力
│   └── run_yolo3d_node.sh        # ROS 2 + venv 起動ラッパー
├── tools/
│   ├── extract_bags.py           # rosbag -> ブレ除去済み RGB + Depth ペア抽出
│   ├── build_yolo_v2.py          # 床平面引き算による仮ラベル生成スクリプト
│   ├── review_labels.html        # ブラウザ単体 YOLO ラベル確認・修正ツール
│   └── train_yolo_colab.ipynb    # Google Colab GPU 学習ノートブック
└── weights/
    └── best.pt                   # 学習済み YOLO11n 重み（5.5 MB）
```

---

## 1. セットアップ（Ubuntu 24.04 + ROS 2 Jazzy）

```bash
# RealSense / ROS 2 パッケージ
sudo apt update
sudo apt install -y \
  ros-jazzy-realsense2-camera \
  ros-jazzy-realsense2-description \
  ros-jazzy-image-transport-plugins \
  ros-jazzy-vision-msgs \
  python3-venv

# UDP 受信バッファ拡張（生画像 / Depth のパケット落ち・ラグ防止）
echo -e "net.core.rmem_max=26214400\nnet.core.rmem_default=26214400" | sudo tee /etc/sysctl.d/99-ros2-udp.conf
sudo sysctl --system

# YOLO 専用 venv（ROS 2 の Python 環境と分離）
python3 -m venv ~/yolo_venv
source ~/yolo_venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

> `cv_bridge` を使わず NumPy `frombuffer` で直接デコードしているため、NumPy 2.x 系と ROS 2 Jazzy の競合を回避できます。

---

## 2. RealSense 起動 & rosbag 録画

```bash
# ターミナル 1: RealSense 起動（640x480 @ 15fps、点群 OFF、同期 ON）
source /opt/ros/jazzy/setup.bash
ros2 launch realsense2_camera rs_launch.py \
  rgb_camera.color_profile:=640x480x15 \
  depth_module.depth_profile:=640x480x15 \
  align_depth.enable:=true \
  enable_sync:=true \
  pointcloud.enable:=false

# ターミナル 2: rosbag 録画
source /opt/ros/jazzy/setup.bash
mkdir -p ~/realsense_bags && cd ~/realsense_bags
ros2 bag record -o bucket_test_01 \
  /camera/camera/color/image_raw \
  /camera/camera/color/camera_info \
  /camera/camera/aligned_depth_to_color/image_raw \
  /camera/camera/aligned_depth_to_color/camera_info
```

---

## 3. リアルタイム 3D 認識ノードの実行

```bash
# ターミナル 1: 認識ノード起動（デフォルトで weights/best.pt を使用）
./perception/run_yolo3d_node.sh --ros-args -p conf_thresh:=0.65

# ターミナル 2: rosbag 再生（実機 RealSense / Unity シミュレータ起動中は不要）
source /opt/ros/jazzy/setup.bash
ros2 bag play ~/realsense_bags/bucket_test_06

# ターミナル 3: 結果確認
source /opt/ros/jazzy/setup.bash
ros2 run rqt_image_view rqt_image_view /perception/debug_image/compressed
ros2 topic echo /perception/objects_json
```

### 主な配信トピック
| トピック | 型 | 内容 |
|---|---|---|
| `/perception/objects_json` | `std_msgs/msg/String` | 検出結果 JSON（`class`, `conf`, `fwd_m`, `left_m`, `up_m`, `dist_m`, `source`） |
| `/perception/markers` | `visualization_msgs/msg/MarkerArray` | RViz 表示用 3D マーカー（カメラ光学座標系） |
| `/perception/debug_image/compressed` | `sensor_msgs/msg/CompressedImage` | 枠・距離・`[DEPTH]`/`[FLOOR]` 表示付き圧縮映像 |

### 実機ロボット固定搭載時のパラメータ
床面投影に使うカメラ取付高さ・俯角を渡すと、床の色に関係なく正確なバックアップ距離が出ます：
```bash
./perception/run_yolo3d_node.sh --ros-args \
  -p conf_thresh:=0.65 \
  -p camera_height_m:=0.50 \
  -p camera_pitch_deg:=25.0
```

---

## 4. 再学習・Jetson Orin Nano 向け高速化

```bash
# rosbag から画像・Depth を抽出
source /opt/ros/jazzy/setup.bash
python3 tools/extract_bags.py --bags ~/realsense_bags/bucket_test_05 ~/realsense_bags/bucket_test_06

# 学習（RTX 3050 4GB VRAM 例）
source ~/yolo_venv/bin/activate
yolo detect train data=/path/to/data.yaml model=yolo11n.pt epochs=80 imgsz=640 batch=8 patience=25 device=0

# Jetson Orin Nano 向け TensorRT エクスポート
yolo export model=weights/best.pt format=engine imgsz=640 half=True
```

エクスポートした `best.engine` は `-p model_path:=/path/to/best.engine` でそのまま認識ノードに読み込めます。

---

## ライセンス

[MIT License](LICENSE) — Copyright (c) 2026 ararobo-kourobo-2027B
