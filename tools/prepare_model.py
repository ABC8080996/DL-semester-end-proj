"""下载固定版本的官方源码/权重，并包装为离线运行的 model.pt。不是训练。"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import urllib.request


CODE_REVISION = "a561b849ebae10a6f5ef49e26c83cbbcd36c71bf"
WEIGHT_REPO = "depth-anything/Depth-Anything-V2-Metric-Hypersim-Small"
WEIGHT_REVISION = "3bc65d4e14a6786a61acec16453c50e12bf5f338"
WEIGHT_NAME = "depth_anything_v2_metric_hypersim_vits.pth"
CONFIG = {"input_short_side": 266, "max_depth": 20.0, "min_depth": 0.1}


def download(url, path, expected_sha256=None, expected_size=None):
    if path.is_file() and expected_sha256:
        with path.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual == expected_sha256:
            return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".part")
    print("Downloading", path.name, flush=True)
    if expected_size:
        # 小范围请求避免一次大文件传输卡住；每段校验范围，最终再校验完整 SHA256。
        chunk_size = 4 * 1024 * 1024
        starts = list(range(0, expected_size, chunk_size))

        def fetch_chunk(start):
            end = min(start + chunk_size, expected_size) - 1
            request = urllib.request.Request(
                url + f"?download=true&chunk={start}",
                headers={"User-Agent": "course-view-synthesis", "Range": f"bytes={start}-{end}"},
            )
            for attempt in range(3):
                try:
                    with urllib.request.urlopen(request, timeout=45) as response:
                        expected_range = f"bytes {start}-{end}/{expected_size}"
                        if response.headers.get("Content-Range") != expected_range:
                            raise RuntimeError("Server returned an unexpected byte range")
                        payload = response.read(end - start + 2)
                    if len(payload) != end - start + 1:
                        raise RuntimeError("Incomplete weight chunk")
                    return payload
                except Exception:
                    if attempt == 2:
                        raise

        with ThreadPoolExecutor(max_workers=4) as executor, temporary.open("wb") as output:
            for index, payload in enumerate(executor.map(fetch_chunk, starts)):
                output.write(payload)
                output.flush()
                print(f"Weights: {index + 1}/{len(starts)} chunks", flush=True)
    else:
        request = urllib.request.Request(url, headers={"User-Agent": "course-view-synthesis"})
        with urllib.request.urlopen(request, timeout=45) as response, temporary.open("wb") as output:
            output.write(response.read())
    with temporary.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if expected_sha256 and actual != expected_sha256:
        raise RuntimeError(f"SHA256 mismatch for {path.name}: {actual}")
    temporary.replace(path)


def fetch_official_assets(root):
    api = f"https://api.github.com/repos/DepthAnything/Depth-Anything-V2/git/trees/{CODE_REVISION}?recursive=1"
    with urllib.request.urlopen(api, timeout=30) as response:
        tree = json.load(response)["tree"]
    prefix = "metric_depth/depth_anything_v2/"
    paths = [entry["path"] for entry in tree if entry["type"] == "blob"
             and entry["path"].startswith(prefix) and entry["path"].endswith(".py")
             and not entry["path"].endswith("util/transform.py")]
    vendor = root / "third_party" / "depth_anything_v2"
    origins = {}
    for upstream_path in paths:
        destination = vendor / upstream_path[len(prefix):]
        url = f"https://raw.githubusercontent.com/DepthAnything/Depth-Anything-V2/{CODE_REVISION}/{upstream_path}"
        download(url, destination)
        original = destination.read_text(encoding="utf-8")
        origins[upstream_path] = hashlib.sha256(destination.read_bytes()).hexdigest()
        if destination.name == "dpt.py":
            # 网络和 state_dict 名称不变。用项目内 torch 预处理替代 OpenCV 辅助接口。
            adapted = original.replace("import cv2\n", "")
            adapted = adapted.replace("from torchvision.transforms import Compose\n", "")
            adapted = adapted.replace("from .util.transform import Resize, NormalizeImage, PrepareForNet\n", "")
            adapted = adapted.split("    @torch.no_grad()\n    def infer_image", 1)[0]
            destination.write_text(
                "# Adapted from Depth Anything V2 (Apache-2.0); see PROVENANCE.json.\n" + adapted,
                encoding="utf-8",
            )
    download(f"https://raw.githubusercontent.com/DepthAnything/Depth-Anything-V2/{CODE_REVISION}/LICENSE", vendor / "LICENSE")
    for package in (root / "third_party", vendor, vendor / "util"):
        init = package / "__init__.py"
        if not init.exists():
            init.write_text("", encoding="utf-8")

    with urllib.request.urlopen(f"https://huggingface.co/api/models/{WEIGHT_REPO}/tree/{WEIGHT_REVISION}", timeout=30) as response:
        metadata = json.load(response)
    file_info = next(item for item in metadata if item["path"] == WEIGHT_NAME)
    expected = file_info["lfs"]["oid"]
    raw_path = root / "outputs" / "pretrained" / WEIGHT_NAME
    download(f"https://huggingface.co/{WEIGHT_REPO}/resolve/{WEIGHT_REVISION}/{WEIGHT_NAME}", raw_path, expected, file_info["size"])
    download(f"https://huggingface.co/{WEIGHT_REPO}/raw/{WEIGHT_REVISION}/README.md", vendor / "WEIGHT_MODEL_CARD.md")
    provenance = {
        "code_repository": "https://github.com/DepthAnything/Depth-Anything-V2",
        "code_revision": CODE_REVISION,
        "upstream_source_sha256": origins,
        "weight_repository": f"https://huggingface.co/{WEIGHT_REPO}",
        "weight_revision": WEIGHT_REVISION,
        "weight_sha256": expected,
        "weight_license": "Apache-2.0 (Small model card)",
        "adaptations": ["Removed OpenCV/torchvision image helper imports and methods from dpt.py; forward and trained parameters unchanged.",
                        "Preprocessing is implemented with torch in model.py; short-side resolution is an explicit baseline setting."],
    }
    (vendor / "PROVENANCE.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    return raw_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="访问官方来源，下载代码和权重；预测时不需要联网")
    parser.add_argument("--input-short-side", type=int, default=CONFIG["input_short_side"])
    args = parser.parse_args()
    if args.input_short_side < 56 or args.input_short_side % 14:
        parser.error("input-short-side must be a multiple of 14 and at least 56")
    root = Path(__file__).resolve().parents[1]
    raw_path = fetch_official_assets(root) if args.download else root / "outputs" / "pretrained" / WEIGHT_NAME
    if not raw_path.is_file():
        parser.error("Missing official weights; run with --download first.")
    import torch

    config = {**CONFIG, "input_short_side": args.input_short_side}
    state_dict = torch.load(raw_path, map_location="cpu", weights_only=True)
    checkpoint = {
        "format": "view-synthesis-baseline-v1", "config": config,
        "depth_state_dict": state_dict,
        "source": {"repository": WEIGHT_REPO, "revision": WEIGHT_REVISION},
        "training": "No local training or fine-tuning. Official pretrained depth plus geometric projection and deterministic fill.",
    }
    temporary = root / "model.pt.part"
    torch.save(checkpoint, temporary)
    temporary.replace(root / "model.pt")
    print("Prepared", root / "model.pt", "bytes:", (root / "model.pt").stat().st_size)
    print("Config:", config)


if __name__ == "__main__":
    main()
