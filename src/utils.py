from pathlib import Path
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_config(path: str | Path = "config.yaml") -> dict:
    cfg_path = PROJECT_ROOT / path if not Path(path).is_absolute() else Path(path)
    with open(cfg_path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def processed_path(name: str, cfg: dict | None = None) -> Path:
    cfg = cfg or load_config()
    p = PROJECT_ROOT / cfg["data"]["processed_dir"] / name
    p.parent.mkdir(parents=True, exist_ok=True)
    return p
