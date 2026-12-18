from pathlib import Path
import sys

RTDETR_ROOT = Path(__file__).resolve().parents[1] / "rt-detr-source" / "rtdetrv2_pytorch"
sys.path.insert(0, str(RTDETR_ROOT))

from src.core import YAMLConfig

CONFIG_PATH = str(Path(__file__).resolve().parents[1] / "configs/rtdetrv2_s_uvh26.yaml")

cfg = YAMLConfig(CONFIG_PATH)

print(cfg.yaml_cfg.keys())