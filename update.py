#!/usr/bin/env python3
"""
Interactive model switcher and configuration updater for llama-server.
Lists available GGUF models in models/, displays their metadata (including native context hardlimit),
allows selecting a model and setting the desired context size (ctx-size),
and re-launches the llama-server Docker container.
"""

from __future__ import annotations

import argparse
import os
import struct
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml
from logger import setup_logger

logger = setup_logger("update_model")

IMAGE_NAME = "llama-server:latest"
CONTAINER_NAME = "llama-server"
SERVER_PORT = 8080


def load_server_config(config_path: Path) -> Dict[str, Any]:
    if not config_path.is_file():
        return {}
    with config_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def extract_gguf_metadata(gguf_path: Path) -> Dict[str, Any]:
    """Parse GGUF header and metadata KV pairs to extract context length and architecture."""
    metadata: Dict[str, Any] = {}
    try:
        with open(gguf_path, "rb") as f:
            magic = f.read(4)
            if magic != b"GGUF":
                return metadata

            version, = struct.unpack("<I", f.read(4))
            if version >= 2:
                tensor_count, kv_count = struct.unpack("<QQ", f.read(16))
            else:
                tensor_count, kv_count = struct.unpack("<II", f.read(8))

            def read_val(vtype: int) -> Any:
                if vtype == 0:
                    return struct.unpack("<B", f.read(1))[0]
                if vtype == 1:
                    return struct.unpack("<b", f.read(1))[0]
                if vtype == 2:
                    return struct.unpack("<H", f.read(2))[0]
                if vtype == 3:
                    return struct.unpack("<h", f.read(2))[0]
                if vtype == 4:
                    return struct.unpack("<I", f.read(4))[0]
                if vtype == 5:
                    return struct.unpack("<i", f.read(4))[0]
                if vtype == 6:
                    return struct.unpack("<f", f.read(4))[0]
                if vtype == 7:
                    return bool(struct.unpack("<B", f.read(1))[0])
                if vtype == 8:
                    sl = struct.unpack("<Q", f.read(8))[0]
                    return f.read(sl).decode("utf-8", errors="replace")
                if vtype == 9:
                    atype, alen = struct.unpack("<IQ", f.read(12))
                    items = [read_val(atype) for _ in range(alen)]
                    return items
                if vtype == 10:
                    return struct.unpack("<Q", f.read(8))[0]
                if vtype == 11:
                    return struct.unpack("<q", f.read(8))[0]
                if vtype == 12:
                    return struct.unpack("<d", f.read(8))[0]
                return None

            for _ in range(kv_count):
                klen = struct.unpack("<Q", f.read(8))[0]
                key = f.read(klen).decode("utf-8", errors="replace")
                vtype = struct.unpack("<I", f.read(4))[0]
                val = read_val(vtype)
                metadata[key] = val
    except Exception as e:
        logger.debug(f"Could not read metadata for {gguf_path.name}: {e}")

    return metadata


def get_model_context_limit(metadata: Dict[str, Any]) -> Optional[int]:
    """Retrieve native context length from model metadata."""
    for key, val in metadata.items():
        if key.endswith(".context_length") and isinstance(val, int):
            return val
    return None


def list_models(models_dir: Path) -> List[Tuple[Path, Optional[int]]]:
    """Scan models_dir for .gguf models, excluding embeddings folder."""
    models: List[Tuple[Path, Optional[int]]] = []
    if not models_dir.is_dir():
        return models

    # List files directly in models_dir first, then subdirectories (excluding embeddings)
    for p in sorted(models_dir.rglob("*.gguf")):
        if "embeddings" in p.parts:
            continue
        meta = extract_gguf_metadata(p)
        ctx = get_model_context_limit(meta)
        models.append((p, ctx))
    return models


def has_nvidia_gpu(server_config: Dict[str, Any]) -> bool:
    gpus = server_config.get("gpu", [])
    if isinstance(gpus, list):
        for g in gpus:
            if isinstance(g, dict) and g.get("vendor") == "NVIDIA":
                return True
    return False


def build_server_params(server_config: Dict[str, Any], ctx_size: int) -> List[str]:
    cpu_info = server_config.get("cpu", {})
    phys_cores = cpu_info.get("physical_cores") or 4
    logical_cores = cpu_info.get("logical_cores") or phys_cores

    threads = max(1, phys_cores - 2 if phys_cores > 4 else max(1, phys_cores - 1))
    batch_size = 2048

    params = [
        "--threads",
        str(threads),
        "--threads-batch",
        str(logical_cores),
        "--ctx-size",
        str(ctx_size),
        "--batch-size",
        str(batch_size),
        "--parallel",
        "1",
        "--cache-type-k",
        "q8_0",
        "--cache-type-v",
        "q8_0",
        "--host",
        "0.0.0.0",
        "--port",
        str(SERVER_PORT),
    ]

    if has_nvidia_gpu(server_config):
        params.extend(["--fit", "on"])

    return params


def run_docker_container(
    base_dir: Path,
    model_path: Path,
    server_params: List[str],
    server_config: Dict[str, Any],
) -> None:
    models_dir = base_dir / "models"
    try:
        rel_model_path = model_path.resolve().relative_to(models_dir.resolve())
        container_model_path = f"/models/{rel_model_path}"
    except ValueError:
        container_model_path = f"/models/{model_path.name}"

    print(f"\n[+] Stopping existing '{CONTAINER_NAME}' container if running...")
    subprocess.run(
        ["docker", "rm", "-f", CONTAINER_NAME],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    gpu_args: List[str] = []
    if has_nvidia_gpu(server_config):
        gpu_args = ["--gpus", "all"]

    run_cmd = (
        [
            "docker",
            "run",
            "-d",
            "--name",
            CONTAINER_NAME,
            "--restart",
            "unless-stopped",
            "-p",
            f"{SERVER_PORT}:{SERVER_PORT}",
        ]
        + gpu_args
        + [
            "-v",
            f"{models_dir.resolve()}:/models:ro",
            IMAGE_NAME,
            "-m",
            container_model_path,
            "--alias",
            model_path.stem,
        ]
        + server_params
    )

    print(f"[+] Launching container with model '{model_path.name}'...")
    logger.info(f"Docker command: {' '.join(run_cmd)}")
    subprocess.check_call(run_cmd)

    print("[+] Waiting for llama-server to become ready...")
    import urllib.request

    url = f"http://127.0.0.1:{SERVER_PORT}/health"
    ready = False
    for i in range(60):
        try:
            with urllib.request.urlopen(url, timeout=2) as response:
                if response.status == 200:
                    ready = True
                    break
        except Exception:
            time.sleep(1)

    if ready:
        print(f"\n[✓] llama-server is healthy and ready on http://localhost:{SERVER_PORT}")
        print(f"    Loaded Model: {model_path.name}")
        print(f"    Alias: {model_path.stem}")
    else:
        print(f"\n[!] Container started, but health check timed out. View logs with:")
        print(f"    docker logs -f {CONTAINER_NAME}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Select a model under models/, set context limit, and run llama-server."
    )
    parser.add_argument(
        "-m", "--model",
        help="Model filename or substring match (e.g. DeepSeek or Huihui). If omitted, interactive prompt is shown."
    )
    parser.add_argument(
        "-c", "--ctx-size",
        type=int,
        help="Context limit in tokens. If omitted, prompts interactively (defaults to model's hardlimit)."
    )
    parser.add_argument(
        "-l", "--list",
        action="store_true",
        help="Only list available models and their context hardlimits, then exit."
    )
    args = parser.parse_args()

    base_dir = Path(__file__).resolve().parent
    models_dir = base_dir / "models"
    config_path = base_dir / "config" / "server-config.yaml"
    server_config = load_server_config(config_path)

    print("==================================================")
    print("        ai-stack: Model Switcher & Runner         ")
    print("==================================================")

    models = list_models(models_dir)
    if not models:
        print(f"[!] No .gguf models found in {models_dir}")
        sys.exit(1)

    print(f"\nAvailable models found in '{models_dir.name}/':\n")
    for idx, (path, ctx_limit) in enumerate(models, 1):
        size_gb = path.stat().st_size / (1024**3)
        ctx_desc = f"{ctx_limit:,} tokens" if ctx_limit else "Unknown"
        print(f"  [{idx}] {path.name}")
        print(f"      Size: {size_gb:.2f} GiB | Context Hardlimit: {ctx_desc}")

    if args.list:
        return

    selected_model: Optional[Path] = None
    hardlimit: Optional[int] = None

    if args.model:
        query = args.model.lower()
        matched = [(p, cl) for (p, cl) in models if query in p.name.lower()]
        if not matched:
            print(f"\n[!] No model matching '{args.model}' found.")
            sys.exit(1)
        selected_model, hardlimit = matched[0]
    else:
        while True:
            try:
                choice = input(f"\nSelect a model [1-{len(models)}] (default: 1): ").strip()
                if not choice:
                    selected_idx = 0
                    break
                selected_idx = int(choice) - 1
                if 0 <= selected_idx < len(models):
                    break
                print(f"Please enter a number between 1 and {len(models)}.")
            except (KeyboardInterrupt, EOFError):
                print("\nAborted.")
                sys.exit(0)
            except ValueError:
                print("Invalid input. Please enter a valid number.")
        selected_model, hardlimit = models[selected_idx]

    print(f"\nSelected Model: {selected_model.name}")
    default_ctx = hardlimit if hardlimit else 32768
    print(f"Native Context Limit: {hardlimit:,} tokens" if hardlimit else "Native Context Limit: Unknown")

    if args.ctx_size:
        chosen_ctx = args.ctx_size
        if hardlimit and chosen_ctx > hardlimit:
            print(f"[!] Warning: requested ctx_size ({chosen_ctx}) exceeds native hardlimit ({hardlimit}).")
    else:
        while True:
            try:
                ctx_input = input(f"Enter desired context limit (tokens) [default: {default_ctx}]: ").strip()
                if not ctx_input:
                    chosen_ctx = default_ctx
                    break
                chosen_ctx = int(ctx_input)
                if chosen_ctx <= 0:
                    print("Context size must be a positive integer.")
                    continue
                if hardlimit and chosen_ctx > hardlimit:
                    confirm = input(
                        f"Warning: {chosen_ctx} exceeds native hardlimit ({hardlimit}). Continue anyway? [y/N]: "
                    ).strip().lower()
                    if confirm not in ("y", "yes"):
                        continue
                break
            except (KeyboardInterrupt, EOFError):
                print("\nAborted.")
                sys.exit(0)
            except ValueError:
                print("Invalid input. Please enter a valid integer for context size.")

    print(f"\nApplying configuration:")
    print(f" - Model: {selected_model.name}")
    print(f" - Context Size: {chosen_ctx:,} tokens")

    server_params = build_server_params(server_config, chosen_ctx)
    run_docker_container(base_dir, selected_model, server_params, server_config)


if __name__ == "__main__":
    main()
