# realsense-perception

交流ロボコン2027「富士登山」向けの、**RealSense D435 カメラでバケツとボールを見つけて距離・位置を出す ROS 2 パッケージ**です（Ubuntu 24.04 / ROS 2 Jazzy）。

- シミュレータ: [ararobo-kourobo-2027B/robot-sim-unity](https://github.com/ararobo-kourobo-2027B/robot-sim-unity)

## これは何？

- カメラ映像から **YOLO（AI）** でバケツ・ボールを見つけます。
- **深度（Depth）** で「何 m 前・何 m 左右にあるか」を計算します。
- 透明バケツで深度が抜けたときは、**床の位置計算（床面投影）** で自動で補います。
- しきい値・トピック名・カメラの高さなどは、**すべて `config/perception.yaml` で変更**できます。

## いまできていること / これからやること

- [x] RealSense D435 での撮影・rosbag 録画
- [x] 2 クラス（`bucket` / `blue_ball`）の試作モデル学習（`weights/best.pt`・147 枚、`mAP50 = 1.000` / `mAP50-95 = 0.787`）
- [x] 正式な ROS 2 パッケージ化（`colcon build` / `ros2 launch` 対応・設定 YAML 分離）
- [ ] 赤ボール・赤/青の色画用紙入りバケツを追加して **4 クラス化**
- [ ] Jetson Orin Nano 用に軽量化（TensorRT 変換）

## フォルダの中身

| フォルダ / ファイル | 役割 |
|---|---|
| `config/perception.yaml` | 認識・3D 推定・描画・RealSense 起動・トピック名の設定（日本語コメント付き） |
| `config/dataset_tools.yaml` | rosbag 抽出・評価動画・仮ラベル作成の設定 |
| `launch/perception.launch.py` | 実機カメラ（任意）＋認識ノードを一括起動 |
| `realsense_perception/` | ROS 2 パッケージ本体（役割ごとにファイル分割） |
| `realsense_perception/venv_bootstrap.py` | `~/yolo_venv` を自動で探して読み込む仕組み |
| `realsense_perception/config_loader.py` | YAML 読み込み・パス解決・GPU/CPU 自動切替 |
| `realsense_perception/image_codec.py` | ROS 画像メッセージのデコード（純 NumPy） |
| `realsense_perception/floor_plane.py` | 緑床の平面推定・固定カメラの床面投影（`z = 0`） |
| `realsense_perception/estimator_3d.py` | 深度＋床面投影ハイブリッド 3D 位置推定 |
| `realsense_perception/visualizer.py` | 確認画像の枠描画・RViz マーカー生成 |
| `realsense_perception/bag_reader.py` | MCAP rosbag 読み込み・RGB/Depth ペアリング |
| `realsense_perception/yolo_3d_node.py` | リアルタイム ROS 2 ノード本体（`yolo_3d_node`） |
| `realsense_perception/eval_bags.py` | rosbag 一括評価・動画出力（`eval_bags`） |
| `weights/best.pt` | 学習済み AI モデル（5.5 MB） |
| `tools/` | 画像切り出し・仮ラベル生成・ブラウザ枠修正（`review_labels.html`）・Colab 学習用 |

## セットアップ（どの PC でも同じ手順）

```bash
# 1. 必要な ROS 2 / Python パッケージを入れる
sudo apt update
sudo apt install -y ros-jazzy-realsense2-camera ros-jazzy-realsense2-description \
  ros-jazzy-image-transport-plugins ros-jazzy-vision-msgs python3-venv python3-yaml

# 2. ラグ・フレーム落ち防止（1 回だけ実行）
echo -e "net.core.rmem_max=26214400\nnet.core.rmem_default=26214400" | sudo tee /etc/sysctl.d/99-ros2-udp.conf
sudo sysctl --system

# 3. YOLO 用の仮想環境を作る（ros2 launch から自動で見つかります）
python3 -m venv ~/yolo_venv
source ~/yolo_venv/bin/activate
pip install -r requirements.txt
deactivate

# 4. ROS 2 ワークスペースに入れてビルド
mkdir -p ~/ros2_ws/src
cd ~/ros2_ws/src
git clone https://github.com/ararobo-kourobo-2027B/realsense-perception.git
cd ~/ros2_ws
source /opt/ros/jazzy/setup.bash
colcon build --symlink-install --packages-select realsense_perception
source ~/ros2_ws/install/setup.bash
```

> 別の場所に仮想環境を作った場合は `export YOLO_VENV=/path/to/your_venv` を設定してください。

## 使い方

### A. 実機 RealSense カメラ ＋ 認識ノードを一括起動（普段はこれだけ！）
```bash
source /opt/ros/jazzy/setup.bash
source ~/ros2_ws/install/setup.bash
ros2 launch realsense_perception perception.launch.py
```

確認映像を見るとき（別ターミナル）:
```bash
source /opt/ros/jazzy/setup.bash
ros2 run rqt_image_view rqt_image_view /perception/debug_image/compressed
```

### B. rosbag 再生 / Unity シミュレータで動かす（カメラ起動なし）
```bash
# ターミナル 1: 認識ノードだけ起動
source /opt/ros/jazzy/setup.bash
source ~/ros2_ws/install/setup.bash
ros2 launch realsense_perception perception.launch.py use_camera:=false

# ターミナル 2: 録画データを流す（Unity 起動中は不要）
source /opt/ros/jazzy/setup.bash
ros2 bag play ~/realsense_bags/bucket_test_06
```

### C. よくある調整（`config/perception.yaml` を編集 or 起動時引数）
- 既定値: `use_camera: true` / `conf_thresh: 0.65` / `imgsz: 416` / `device: auto`（GPU・CPU 自動判定）
- GPU 環境でより細かく見たいとき: `imgsz:=640`
- ロボットに固定搭載するとき: `camera_height_m:=0.50 camera_pitch_deg:=25.0`
- もっと拾いたい / 誤検出を減らしたいとき: `conf_thresh:=0.45` など

### D. RealSense で rosbag を録画する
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

### E. 再学習・評価・Jetson 用変換
```bash
# rosbag から画像・深度を切り出す
source /opt/ros/jazzy/setup.bash
python3 ~/ros2_ws/src/realsense-perception/tools/extract_bags.py --bags ~/realsense_bags/bucket_test_05

# 録画データの一括評価 & MP4 動画出力
source ~/ros2_ws/install/setup.bash
ros2 run realsense_perception eval_bags --bags-dir ~/realsense_bags

# GPU 学習（RTX 3050 4GB 例）
source ~/yolo_venv/bin/activate
yolo detect train data=/path/to/data.yaml model=yolo11n.pt epochs=80 imgsz=640 batch=8 device=0

# Jetson 用 TensorRT 変換（変換後は model_path:=.../best.engine で起動）
yolo export model=weights/best.pt format=engine imgsz=640 half=True
```

## 出力トピック

| トピック | 内容 |
|---|---|
| `/perception/objects_json` | 見つけた物の種類・信頼度・前後/左右の距離（JSON） |
| `/perception/markers` | RViz 表示用の 3D マーカー |
| `/perception/debug_image/compressed` | 枠と距離入りの確認用映像（軽量 JPEG） |

## 注意・ライセンス

- 生画像・動画・rosbag（`.mcap`）は容量とプライバシー保護のため Git には入れません（`.gitignore` で除外済み）。
- [MIT License](LICENSE) — Copyright (c) 2026 ararobo-kourobo-2027B
