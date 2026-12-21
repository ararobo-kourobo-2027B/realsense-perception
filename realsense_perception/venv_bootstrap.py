"""YOLO 用仮想環境（venv）を自動で sys.path に追加するブートストラップ。

`ros2 run` や `ros2 launch` はシステムの Python を使うため、
`ultralytics` や `torch` を `~/yolo_venv` などの別環境に分離していても
環境変数やシェルスクリプトなしでそのまま起動できるようにします。

注意: このファイルは標準ライブラリのみに依存し、numpy 等より先に import します。
"""

import glob
import importlib.util
import os
import sys
from typing import List, Optional


def _candidate_venvs() -> List[str]:
    """探索する仮想環境ディレクトリの優先順位リストを返す。"""
    candidates: List[str] = []
    env_venv = os.environ.get("YOLO_VENV")
    if env_venv:
        candidates.append(os.path.expanduser(env_venv))

    home = os.path.expanduser("~")
    candidates.append(os.path.join(home, "yolo_venv"))
    candidates.append(os.path.join(home, ".venv"))
    return candidates


def ensure_yolo_venv() -> Optional[str]:
    """`ultralytics` が見つからない場合、仮想環境の site-packages を先頭に追加する。

    Returns:
        追加した site-packages のパス。既に import 可能または未発見なら None。
    """
    if importlib.util.find_spec("ultralytics") is not None:
        return None

    for venv_dir in _candidate_venvs():
        if not os.path.isdir(venv_dir):
            continue
        for site_dir in sorted(glob.glob(os.path.join(venv_dir, "lib", "python*", "site-packages"))):
            if os.path.isdir(site_dir) and site_dir not in sys.path:
                sys.path.insert(0, site_dir)
                if importlib.util.find_spec("ultralytics") is not None:
                    return site_dir
    return None


def import_ultralytics_or_raise():
    """仮想環境を自動探索した上で `ultralytics.YOLO` を返す。"""
    ensure_yolo_venv()
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError(
            "`ultralytics` が見つかりませんでした。\n"
            "以下の手順で ~/yolo_venv にインストールするか、環境変数 YOLO_VENV でパスを指定してください:\n"
            "  python3 -m venv ~/yolo_venv\n"
            "  source ~/yolo_venv/bin/activate\n"
            "  pip install -r requirements.txt"
        ) from exc
    return YOLO
