#!/usr/bin/env python3
"""
Build and run llama-server Docker container optimized according to config/server-config.yaml.
Finds a GGUF model in the models/ directory and launches llama-server container.
"""

from __future__ import annotations

import glob
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml
from logger import setup_logger

logger = setup_logger("llama_server")

IMAGE_NAME = "llama-server:latest"
CONTAINER_NAME = "llama-server"
SERVER_PORT = 8080


def load_server_config(config_path: Path) -> Dict[str, Any]:
    if not config_path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def find_model(models_dir: Path) -> Path:
    """Find the first available GGUF model file in models_dir."""
    candidates = list(models_dir.glob("*.gguf")) + list(models_dir.glob("**/*.gguf"))
    if not candidates:
        raise FileNotFoundError(f"No .gguf model found inside {models_dir}")
    # Prioritize first found
    model_path = candidates[0].resolve()
    logger.info(f"Selected model: {model_path.name} ({model_path})")
    return model_path


def has_nvidia_gpu(server_config: Dict[str, Any]) -> bool:
    """Check if server-config.yaml detects an NVIDIA GPU."""
    gpus = server_config.get("gpu", [])
    if isinstance(gpus, list):
        for g in gpus:
            if isinstance(g, dict) and g.get("vendor") == "NVIDIA":
                return True
    return False


def build_docker_image(base_dir: Path, server_config: Dict[str, Any]) -> None:
    use_cuda = has_nvidia_gpu(server_config)
    dockerfile_rel = ".devops/cuda.Dockerfile" if use_cuda else ".devops/cpu.Dockerfile"
    dockerfile_path = base_dir / "dependencies" / "llama.cpp" / dockerfile_rel
    context_path = base_dir / "dependencies" / "llama.cpp"

    if not dockerfile_path.is_file():
        raise FileNotFoundError(f"Dockerfile not found at {dockerfile_path}")

    logger.info(f"Checking/building Docker image '{IMAGE_NAME}' (CUDA={use_cuda})...")
    # Check if image already exists
    img_check = subprocess.run(
        ["docker", "image", "inspect", IMAGE_NAME],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    if img_check.returncode == 0:
        logger.info(f"Docker image '{IMAGE_NAME}' is already built.")
        return

    logger.info(f"Building Docker image '{IMAGE_NAME}' from {dockerfile_path} (target: server)...")
    build_cmd = [
        "docker",
        "build",
        "-t",
        IMAGE_NAME,
        "-f",
        str(dockerfile_path),
        "--target",
        "server",
        str(context_path),
    ]
    subprocess.check_call(build_cmd)
    logger.info(f"Docker image '{IMAGE_NAME}' successfully built.")


def calculate_server_params(server_config: Dict[str, Any]) -> List[str]:
    """Calculate optimized server parameters based on localhost capabilities."""
    cpu_info = server_config.get("cpu", {})
    phys_cores = cpu_info.get("physical_cores") or 4
    logical_cores = cpu_info.get("logical_cores") or phys_cores

    # Allocate threads: Leave 1 or 2 cores for system / frontend
    threads = max(1, phys_cores - 2 if phys_cores > 4 else max(1, phys_cores - 1))

    # RAM considerations
    ram_info = server_config.get("memory", {}).get("ram", {})
    total_bytes = ram_info.get("total_bytes") or (8 * 1024 * 1024 * 1024)
    total_gib = total_bytes / (1024**3)

    # Context size tuning: default to 256000 context for large prompt processing
    ctx_size = 256000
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
        # Enable GPU auto-fit to dynamically utilize maximum available VRAM safely
        params.extend(["--fit", "on"])
        logger.info("NVIDIA GPU detected: enabled GPU acceleration (--fit on).")

    logger.info(
        f"Optimized parameters for {phys_cores} cores / {total_gib:.1f} GiB RAM: "
        f"threads={threads}, threads-batch={logical_cores}, ctx-size={ctx_size}, batch-size={batch_size}"
    )
    return params


def run_docker_container(base_dir: Path, model_path: Path, server_params: List[str], server_config: Dict[str, Any]) -> None:
    """Stop previous container if running and run the new llama-server."""
    # Check if container already exists and stop/remove it
    logger.info(f"Checking existing container '{CONTAINER_NAME}'...")
    subprocess.run(
        ["docker", "rm", "-f", CONTAINER_NAME],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    models_dir = base_dir / "models"
    container_model_path = f"/models/{model_path.name}"

    gpu_args: List[str] = []
    if has_nvidia_gpu(server_config):
        gpu_args = ["--gpus", "all"]

    run_cmd = [
        "docker",
        "run",
        "-d",
        "--name",
        CONTAINER_NAME,
        "--restart",
        "unless-stopped",
        "-p",
        f"{SERVER_PORT}:{SERVER_PORT}",
    ] + gpu_args + [
        "-v",
        f"{models_dir.resolve()}:/models:ro",
        IMAGE_NAME,
        "-m",
        container_model_path,
        "--alias",
        model_path.stem,
    ] + server_params

    logger.info(f"Running Docker command: {' '.join(run_cmd)}")
    subprocess.check_call(run_cmd)

    logger.info(f"Waiting for {CONTAINER_NAME} to become healthy...")
    # Poll for server response
    import urllib.request

    url = f"http://127.0.0.1:{SERVER_PORT}/health"
    ready = False
    for _ in range(60):
        try:
            with urllib.request.urlopen(url, timeout=2) as response:
                if response.status == 200:
                    ready = True
                    break
        except Exception:
            time.sleep(1)

    if ready:
        logger.info(f"llama-server is healthy and listening on port {SERVER_PORT} (model: {model_path.name})")
    else:
        logger.warning("Container started, but health check is still pending. Check 'docker logs llama-server'.")


def start_llama_server(base_dir: Path) -> None:
    config_path = base_dir / "config" / "server-config.yaml"
    models_dir = base_dir / "models"

    server_config = load_server_config(config_path)
    model_path = find_model(models_dir)
    build_docker_image(base_dir, server_config)
    server_params = calculate_server_params(server_config)
    run_docker_container(base_dir, model_path, server_params, server_config)


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    start_llama_server(base_dir)


if __name__ == "__main__":
    main()
