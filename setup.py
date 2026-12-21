import glob
import os
from setuptools import find_packages, setup

package_name = "realsense_perception"

setup(
    name=package_name,
    version="0.2.0",
    packages=find_packages(exclude=["test", "tools"]),
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package_name}"]),
        (f"share/{package_name}", ["package.xml"]),
        # YAML・カメラ設定ファイルを share/realsense_perception/config へ配置
        (
            f"share/{package_name}/config",
            [p for p in glob.glob("config/*") if os.path.isfile(p)],
        ),
        # launch ファイルを share/realsense_perception/launch へ配置
        (
            f"share/{package_name}/launch",
            sorted(glob.glob("launch/*.launch.py")),
        ),
        # 学習済みモデル重みを share/realsense_perception/weights へ配置
        (
            f"share/{package_name}/weights",
            sorted(glob.glob("weights/*.pt")),
        ),
    ],
    install_requires=["setuptools", "PyYAML"],
    zip_safe=True,
    maintainer="ararobo-kourobo-2027B",
    maintainer_email="aroe0725@gmail.com",
    description="交流ロボコン2027向け RealSense D435 + YOLO11 + 深度/床面投影ハイブリッド 3D 物体認識パッケージ",
    license="MIT",
    entry_points={
        "console_scripts": [
            "yolo_3d_node = realsense_perception.yolo_3d_node:main",
            "eval_bags = realsense_perception.eval_bags:main",
        ],
    },
)
