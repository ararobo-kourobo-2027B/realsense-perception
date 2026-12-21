# realsense-perception

RealSense D435 でバケツ・ボールを検出し、深度（＋透明物体向けの床面投影）で位置を出す **ROS 2 パッケージ**です（Ubuntu 24.04 / ROS 2 Jazzy）。  
シミュレータ: [robot-sim-unity](https://github.com/ararobo-kourobo-2027B/robot-sim-unity)

## 進捗

- [x] 2 クラス（`bucket` / `blue_ball`）学習済み（`weights/best.pt`）
- [x] ROS 2 パッケージ化・設定 YAML 化・一括起動対応
- [ ] 赤ボール・色画用紙入りバケツを追加して 4 クラス化
- [ ] Jetson Orin Nano 用に TensorRT 変換

## セットアップ

```bash
sudo apt update && sudo apt install -y ros-jazzy-realsense2-camera ros-jazzy-realsense2-description \
  ros-jazzy-image-transport-plugins ros-jazzy-vision-msgs python3-venv python3-yaml

# ラグ防止（初回のみ）
echo -e "net.core.rmem_max=26214400\nnet.core.rmem_default=26214400" | sudo tee /etc/sysctl.d/99-ros2-udp.conf
sudo sysctl --system

# clone & ビルド
mkdir -p ~/ros2_ws/src && cd ~/ros2_ws/src
git clone https://github.com/ararobo-kourobo-2027B/realsense-perception.git
cd ~/ros2_ws && source /opt/ros/jazzy/setup.bash
colcon build --symlink-install --packages-select realsense_perception

# YOLO 仮想環境
python3 -m venv ~/yolo_venv && source ~/yolo_venv/bin/activate
pip install -r ~/ros2_ws/src/realsense-perception/requirements.txt && deactivate
```

## 起動

```bash
# 実機カメラ ＋ 認識ノードを一括起動
source /opt/ros/jazzy/setup.bash && source ~/ros2_ws/install/setup.bash
ros2 launch realsense_perception perception.launch.py

# rosbag / Unity 用（カメラなし）
ros2 launch realsense_perception perception.launch.py use_camera:=false

# CPU モードに切り替え（既定は GPU）
ros2 launch realsense_perception perception.launch.py use_cpu:=true

# 確認映像（別ターミナル、「準備完了」が出てから実行）
source /opt/ros/jazzy/setup.bash
ros2 run rqt_image_view rqt_image_view /perception/debug_image
```

> 圧縮映像を見たい場合は引数なしで `ros2 run rqt_image_view rqt_image_view` を開き、左上のプルダウンから `/perception/debug_image/compressed` を選んでください（引数に `/compressed` を直書きすると映りません）。

## 設定と出力トピック

しきい値・解像度・カメラ高さ・トピック名は **`config/perception.yaml`** で変更できます（既定: GPU / `imgsz: 640`・CPU 時 `416` / `conf_thresh: 0.65`）。

| トピック | 内容 |
|---|---|
| `/perception/objects_json` | 検出結果・前後/左右の距離（JSON） |
| `/perception/markers` | RViz 表示用の 3D マーカー |
| `/perception/debug_image`（＋`/compressed`） | 枠・距離入りの確認映像（購読時のみ配信） |

## フォルダ構成

| フォルダ | 内容 |
|---|---|
| `config/` | 設定 YAML（認識・データツール） |
| `launch/` | 一括起動ファイル（`perception.launch.py`） |
| `realsense_perception/` | ROS 2 ノード・3D 推定・描画・評価コード |
| `weights/` | 学習済みモデル（`best.pt`） |
| `tools/` | データ抽出・ラベル作成・Colab 学習用ツール |

生画像・動画・rosbag は Git 管理外です（`.gitignore` 済み）。  
[MIT License](LICENSE) — Copyright (c) 2026 ararobo-kourobo-2027B
