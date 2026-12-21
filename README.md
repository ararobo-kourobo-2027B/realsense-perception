# realsense-perception

交流ロボコン2027「富士登山」向けの、**RealSense D435 カメラでバケツとボールを見つけて距離・位置を出す**リポジトリです（Ubuntu 24.04 / ROS 2 Jazzy）。

- シミュレータ: [ararobo-kourobo-2027B/robot-sim-unity](https://github.com/ararobo-kourobo-2027B/robot-sim-unity)

## これは何？

- カメラ映像から **YOLO（AI）** でバケツ・ボールを見つけます。
- **深度（Depth）** で「何 m 前・何 m 左右にあるか」を計算します。
- 透明バケツで深度が抜けたときは、**床の位置計算（床面投影）** で自動で補います。

## いまできていること / これからやること

- [x] RealSense D435 での撮影・rosbag 録画
- [x] 2 クラス（`bucket` / `blue_ball`）の試作モデル学習（`weights/best.pt`・147 枚）
- [x] 検証結果: `mAP50 = 1.000` / `mAP50-95 = 0.787`（RTX 3050 で約 80〜120 FPS）
- [x] ROS 2 でリアルタイムに検出＋距離出力
- [ ] 赤ボール・赤/青の色画用紙入りバケツを追加して **4 クラス化**
- [ ] Jetson Orin Nano 用に軽量化（TensorRT 変換）

## フォルダの中身

| フォルダ | 中身 |
|---|---|
| `weights/` | 学習済み AI モデル（`best.pt`） |
| `perception/` | カメラ映像から検出・距離計算して ROS 2 で送るプログラム |
| `tools/` | rosbag からの画像切り出し・ラベル確認（`review_labels.html`）・Colab 学習用ファイル |
| `config/` | カメラ設定と学習用テンプレート |

## 使い方（最短手順）

### 1. 初回セットアップ
```bash
sudo apt update
sudo apt install -y ros-jazzy-realsense2-camera ros-jazzy-realsense2-description \
  ros-jazzy-image-transport-plugins ros-jazzy-vision-msgs python3-venv

# ラグ・フレーム落ち防止（1 回だけ実行）
echo -e "net.core.rmem_max=26214400\nnet.core.rmem_default=26214400" | sudo tee /etc/sysctl.d/99-ros2-udp.conf
sudo sysctl --system

# YOLO 用の Python 環境を作る
python3 -m venv ~/yolo_venv
source ~/yolo_venv/bin/activate
pip install -r requirements.txt
```

### 2. 認識を動かす
```bash
# ターミナル 1: 認識ノード起動
./perception/run_yolo3d_node.sh --ros-args -p conf_thresh:=0.65

# ターミナル 2: 録画データを流す（実機カメラ・Unity 起動中は不要）
source /opt/ros/jazzy/setup.bash
ros2 bag play ~/realsense_bags/bucket_test_06

# ターミナル 3: 結果を見る
source /opt/ros/jazzy/setup.bash
ros2 run rqt_image_view rqt_image_view /perception/debug_image/compressed
```

> - GPU がある PC では自動で GPU、ない PC（ノート等）では自動で CPU を使います（CPU で重いときは `-p imgsz:=416` を付けると軽くなります）。
> - ロボットにカメラを固定するときは `-p camera_height_m:=0.50 -p camera_pitch_deg:=25.0` のように高さと下向き角度を渡します。

### 3. RealSense で録画する
```bash
# ターミナル 1: カメラ起動（軽くするため点群 OFF・640x480 @ 15fps）
source /opt/ros/jazzy/setup.bash
ros2 launch realsense2_camera rs_launch.py \
  rgb_camera.color_profile:=640x480x15 depth_module.depth_profile:=640x480x15 \
  align_depth.enable:=true enable_sync:=true pointcloud.enable:=false

# ターミナル 2: 録画（Ctrl+C で停止）
source /opt/ros/jazzy/setup.bash
mkdir -p ~/realsense_bags && cd ~/realsense_bags
ros2 bag record -o bucket_test_01 \
  /camera/camera/color/image_raw /camera/camera/color/camera_info \
  /camera/camera/aligned_depth_to_color/image_raw /camera/camera/aligned_depth_to_color/camera_info
```

### 4. 再学習・Jetson 用変換
```bash
# rosbag から画像を切り出す
source /opt/ros/jazzy/setup.bash
python3 tools/extract_bags.py --bags ~/realsense_bags/bucket_test_05 ~/realsense_bags/bucket_test_06

# GPU で学習（RTX 3050 4GB 例）
source ~/yolo_venv/bin/activate
yolo detect train data=/path/to/data.yaml model=yolo11n.pt epochs=80 imgsz=640 batch=8 device=0

# Jetson 用に変換（変換後は -p model_path:=.../best.engine で読み込み）
yolo export model=weights/best.pt format=engine imgsz=640 half=True
```

## 出力トピック

| トピック | 内容 |
|---|---|
| `/perception/objects_json` | 見つけた物の種類・信頼度・前後/左右の距離（JSON） |
| `/perception/markers` | RViz 表示用の 3D マーカー |
| `/perception/debug_image/compressed` | 枠と距離入りの確認用映像（軽量） |

## 注意・ライセンス

- 生画像・動画・rosbag（`.mcap`）は容量とプライバシー保護のため Git には入れません（`.gitignore` で除外済み）。
- [MIT License](LICENSE) — Copyright (c) 2026 ararobo-kourobo-2027B
