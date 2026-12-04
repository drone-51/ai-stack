#!/usr/bin/env python3
"""
Build and run LibreChat Docker container connected to MongoDB and llama-server.
"""

from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path

from logger import setup_logger

logger = setup_logger("librechat")

LIBRECHAT_IMAGE = "librechat:latest"
MONGO_IMAGE = "mongo:8.0.20"
LIBRECHAT_CONTAINER = "LibreChat"
MONGO_CONTAINER = "chat-mongodb"
LIBRECHAT_PORT = 3080
MONGO_PORT = 27017


def ensure_librechat_config(base_dir: Path) -> Path:
    config_dir = base_dir / "config"
    config_dir.mkdir(parents=True, exist_ok=True)

    # 1. Ensure librechat.yaml exists
    yaml_path = config_dir / "librechat.yaml"
    if not yaml_path.exists():
        logger.info(f"Creating default {yaml_path}...")
        yaml_content = """version: "1.3.17"
cache: true

endpoints:
  custom:
    - name: "llama.cpp"
      apiKey: "secret_llama"
      baseURL: "http://host.docker.internal:8080/v1"
      models:
        default: ["LFM2-350M-Q4_K_M"]
        fetch: true
      titleConvo: true
      titleModel: "LFM2-350M-Q4_K_M"
      modelDisplayLabel: "Llama.cpp (Local)"
      dropParams: ["stop"]
"""
        yaml_path.write_text(yaml_content, encoding="utf-8")

    # 2. Ensure environment file exists
    env_path = config_dir / "librechat_env.txt"
    if not env_path.exists():
        logger.info(f"Generating credentials and creating {env_path}...")
        import secrets

        jwt_secret = secrets.token_hex(32)
        jwt_refresh = secrets.token_hex(32)
        creds_key = secrets.token_hex(32)
        creds_iv = secrets.token_hex(16)

        env_content = f"""HOST=0.0.0.0
PORT={LIBRECHAT_PORT}
MONGO_URI=mongodb://{MONGO_CONTAINER}:27017/LibreChat

DOMAIN_CLIENT=http://localhost:{LIBRECHAT_PORT}
DOMAIN_SERVER=http://localhost:{LIBRECHAT_PORT}

JWT_SECRET={jwt_secret}
JWT_REFRESH_SECRET={jwt_refresh}
CREDS_KEY={creds_key}
CREDS_IV={creds_iv}

CONFIG_PATH=/app/librechat.yaml

ENDPOINTS=custom
NO_INDEX=true
CHECK_BALANCE=false
ALLOW_REGISTRATION=true
SCHEDULES_SINGLE_PROCESS=true
"""
        env_path.write_text(env_content, encoding="utf-8")

    return yaml_path


def get_host_architecture(base_dir: Path) -> str:
    """Retrieve host architecture from server-config.yaml or system fallback."""
    config_path = base_dir / "config" / "server-config.yaml"
    import yaml
    if config_path.is_file():
        try:
            with config_path.open("r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
            arch = (
                data.get("cpu", {}).get("architecture")
                or data.get("kernel_version", {}).get("architecture")
            )
            if arch:
                return str(arch)
        except Exception:
            pass

    try:
        return subprocess.check_output(["uname", "-m"], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        import platform
        return platform.machine()


def build_librechat_image(base_dir: Path) -> None:
    librechat_src = base_dir / "dependencies" / "LibreChat"
    arch = get_host_architecture(base_dir)

    # Select architecture-specific Dockerfile if present, otherwise default Dockerfile
    if arch in {"aarch64", "arm64"} and (librechat_src / "Dockerfile.arm64").is_file():
        dockerfile = librechat_src / "Dockerfile.arm64"
    else:
        dockerfile = librechat_src / "Dockerfile"

    if not librechat_src.is_dir():
        raise FileNotFoundError(f"LibreChat source repository not found at {librechat_src}")

    # Check if image already exists
    img_check = subprocess.run(
        ["docker", "image", "inspect", LIBRECHAT_IMAGE],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    if img_check.returncode == 0:
        logger.info(f"Docker image '{LIBRECHAT_IMAGE}' is already built.")
        return

    logger.info(f"Building Docker image '{LIBRECHAT_IMAGE}' using {dockerfile.name} (arch={arch})...")
    build_cmd = [
        "docker",
        "build",
        "-t",
        LIBRECHAT_IMAGE,
        "-f",
        str(dockerfile),
        str(librechat_src),
    ]
    subprocess.check_call(build_cmd)
    logger.info(f"Docker image '{LIBRECHAT_IMAGE}' successfully built.")


def start_mongodb() -> None:
    logger.info(f"Checking MongoDB container '{MONGO_CONTAINER}'...")
    check = subprocess.run(
        ["docker", "container", "inspect", MONGO_CONTAINER],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    if check.returncode != 0:
        logger.info(f"Starting {MONGO_CONTAINER}...")
        subprocess.check_call(
            [
                "docker",
                "run",
                "-d",
                "--name",
                MONGO_CONTAINER,
                "--restart",
                "unless-stopped",
                "-p",
                f"{MONGO_PORT}:27017",
                MONGO_IMAGE,
                "--noauth",
            ]
        )
    else:
        # Ensure it's running
        subprocess.run(["docker", "start", MONGO_CONTAINER], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        logger.info(f"MongoDB container '{MONGO_CONTAINER}' is running.")


def start_librechat(base_dir: Path) -> None:
    yaml_path = ensure_librechat_config(base_dir)
    env_path = base_dir / "config" / "librechat_env.txt"

    build_librechat_image(base_dir)
    start_mongodb()

    # Recreate or start LibreChat container
    logger.info(f"Checking LibreChat container '{LIBRECHAT_CONTAINER}'...")
    subprocess.run(["docker", "rm", "-f", LIBRECHAT_CONTAINER], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    # Check if rag_api container is currently running before linking it
    link_args = ["--link", f"{MONGO_CONTAINER}:{MONGO_CONTAINER}"]
    rag_check = subprocess.run(
        ["docker", "inspect", "-f", "{{.State.Running}}", "rag_api"],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
    )
    if rag_check.returncode == 0 and rag_check.stdout.strip() == "true":
        link_args.extend(["--link", "rag_api:rag_api"])

    run_cmd = [
        "docker",
        "run",
        "-d",
        "--name",
        LIBRECHAT_CONTAINER,
        "--restart",
        "unless-stopped",
        "-p",
        f"{LIBRECHAT_PORT}:{LIBRECHAT_PORT}",
        "--add-host",
        "host.docker.internal:host-gateway",
    ] + link_args + [
        "--env-file",
        str(env_path),
        "-v",
        f"{yaml_path.resolve()}:/app/librechat.yaml:ro",
        LIBRECHAT_IMAGE,
    ]

    logger.info(f"Launching LibreChat container: {' '.join(run_cmd)}")
    subprocess.check_call(run_cmd)

    logger.info(f"Waiting for LibreChat to be accessible on http://localhost:{LIBRECHAT_PORT}...")
    import urllib.request

    ready = False
    for _ in range(30):
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{LIBRECHAT_PORT}/api/config", timeout=2) as resp:
                if resp.status == 200:
                    ready = True
                    break
        except Exception:
            time.sleep(2)

    if ready:
        logger.info(f"LibreChat is successfully running at http://localhost:{LIBRECHAT_PORT}")
    else:
        logger.warning("LibreChat container started. It might take a moment to finish initialization.")


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    start_librechat(base_dir)


if __name__ == "__main__":
    main()
