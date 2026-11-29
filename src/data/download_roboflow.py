"""Download the Roboflow Universe datasets listed in configs/sources.yaml.

Each source with a `roboflow:` block is downloaded in YOLO format into its `root`
folder. A source whose root already has a data.yaml is skipped. If `version` is not
given, the latest version of the dataset is used.

The API key is read from the ROBOFLOW_API_KEY environment variable, so it never ends
up in the code or the notebook output. On Kaggle, store it under Add-ons → Secrets.

    ROBOFLOW_API_KEY=... python -m src.data.download_roboflow --config configs/sources.yaml
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import requests

from src.utils import load_yaml

API = "https://api.roboflow.com"
FORMATS = ("yolov11", "yolov8")  # same folder layout; yolov8 is the fallback for older package versions


def latest_version(workspace: str, project: str, api_key: str) -> int:
    r = requests.get(f"{API}/{workspace}/{project}", params={"api_key": api_key}, timeout=30)
    if r.status_code != 200:
        raise RuntimeError(f"Roboflow returned HTTP {r.status_code} for {workspace}/{project}. "
                           "Check the API key and the workspace/project names.")
    versions = r.json().get("versions") or []
    if not versions:
        raise RuntimeError(f"{workspace}/{project} has no downloadable versions")
    return max(int(v["id"].rsplit("/", 1)[-1]) for v in versions)


def download(rf, workspace: str, project: str, version: int, out: Path) -> Path:
    ver = rf.workspace(workspace).project(project).version(version)
    last_err = None
    for fmt in FORMATS:
        try:
            ver.download(fmt, location=str(out), overwrite=True)
            return out
        except Exception as e:  # unsupported format name in this roboflow version, etc.
            last_err = e
    raise RuntimeError(f"Download failed for {workspace}/{project} v{version}: {last_err}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/sources.yaml")
    args = ap.parse_args()

    api_key = os.environ.get("ROBOFLOW_API_KEY")
    if not api_key:
        raise SystemExit("Set ROBOFLOW_API_KEY first (on Kaggle: Add-ons → Secrets).")

    from roboflow import Roboflow  # imported here so the rest of the project works without it
    rf = Roboflow(api_key=api_key)

    for src in load_yaml(args.config)["sources"]:
        info = src.get("roboflow")
        if not info:
            continue
        out = Path(src["root"])
        if (out / "data.yaml").exists():
            print(f"[{src['name']}] already downloaded at {out}")
            continue
        version = info.get("version") or latest_version(info["workspace"], info["project"], api_key)
        print(f"[{src['name']}] downloading {info['workspace']}/{info['project']} v{version} -> {out}")
        download(rf, info["workspace"], info["project"], int(version), out)
        names = load_yaml(out / "data.yaml").get("names")
        print(f"[{src['name']}] done. Classes in this dataset: {names}")


if __name__ == "__main__":
    main()
