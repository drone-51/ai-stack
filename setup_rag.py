#!/usr/bin/env python3
"""
RAG Setup & Orchestration:
- Downloads bge-small embedding model into models/embeddings/
- Builds & runs llama-embedding container on port 8081
- Runs pgvector (vectordb) container
- Runs LibreChat RAG API container (rag_api) on port 8000
- Configures LibreChat environment and YAML with fileSearch and file upload capabilities
  (PDF, TXT, CSV, EPUB)
"""

from __future__ import annotations

import os
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Optional

from logger import setup_logger

logger = setup_logger("rag")

EMBEDDING_IMAGE = "llama-server:latest"
EMBEDDING_CONTAINER = "llama-embedding"
EMBEDDING_PORT = 8081

VECTORDB_IMAGE = "pgvector/pgvector:0.8.0-pg15-trixie"
VECTORDB_CONTAINER = "vectordb"

RAG_API_IMAGE = "librechat-rag-api:latest"
RAG_API_CONTAINER = "rag_api"
RAG_PORT = 8000


def build_rag_api_image(base_dir: Path) -> None:
    rag_src = base_dir / "dependencies" / "rag-api"
    dockerfile = rag_src / "Dockerfile"

    if not dockerfile.is_file():
        logger.warning(f"RAG API Dockerfile not found at {dockerfile}, falling back to remote image.")
        return

    img_check = subprocess.run(
        ["docker", "image", "inspect", RAG_API_IMAGE],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    if img_check.returncode == 0:
        logger.info(f"Docker image '{RAG_API_IMAGE}' is already built.")
        return

    logger.info(f"Building Docker image '{RAG_API_IMAGE}' from {dockerfile}...")
    build_cmd = [
        "docker",
        "build",
        "-t",
        RAG_API_IMAGE,
        "-f",
        str(dockerfile),
        str(rag_src),
    ]
    subprocess.check_call(build_cmd)
    logger.info(f"Docker image '{RAG_API_IMAGE}' successfully built.")

EMBEDDING_URL = (
    "https://huggingface.co/CompendiumLabs/bge-small-en-v1.5-gguf/resolve/main/bge-small-en-v1.5-q8_0.gguf"
)
EMBEDDING_MODEL_NAME = "bge-small-en-v1.5-q8_0.gguf"
EMBEDDING_ALIAS = "bge-small"


def ensure_embedding_model(base_dir: Path) -> Path:
    embed_dir = base_dir / "models" / "embeddings"
    embed_dir.mkdir(parents=True, exist_ok=True)
    model_path = embed_dir / EMBEDDING_MODEL_NAME

    # Check if backup copy exists first to save bandwidth
    backup_file = Path("/home/noid/code/niudom/ai-stack-bk/models/embeddings") / EMBEDDING_MODEL_NAME
    if not model_path.is_file() and backup_file.is_file():
        logger.info(f"Copying embedding model from {backup_file}...")
        import shutil

        shutil.copyfile(backup_file, model_path)

    if not model_path.is_file() or model_path.stat().st_size == 0:
        logger.info(f"Downloading embedding model from {EMBEDDING_URL}...")
        urllib.request.urlretrieve(EMBEDDING_URL, model_path)
        logger.info(f"Embedding model downloaded to {model_path} ({model_path.stat().st_size} bytes).")
    else:
        logger.info(f"Embedding model ready at {model_path}.")

    return model_path


def start_llama_embedding(base_dir: Path, model_path: Path) -> None:
    logger.info(f"Checking existing '{EMBEDDING_CONTAINER}' container...")
    subprocess.run(["docker", "rm", "-f", EMBEDDING_CONTAINER], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    models_dir = base_dir / "models"
    container_model_path = f"/models/embeddings/{model_path.name}"

    gpu_args: List[str] = []
    # Check if GPU is present in server-config.yaml
    config_path = base_dir / "config" / "server-config.yaml"
    import yaml
    if config_path.is_file():
        try:
            with config_path.open("r", encoding="utf-8") as f:
                cfg = yaml.safe_load(f) or {}
            for g in cfg.get("gpu", []):
                if isinstance(g, dict) and g.get("vendor") == "NVIDIA":
                    gpu_args = ["--gpus", "all"]
                    break
        except Exception:
            pass

    run_cmd = [
        "docker",
        "run",
        "-d",
        "--name",
        EMBEDDING_CONTAINER,
        "--restart",
        "unless-stopped",
        "-p",
        f"{EMBEDDING_PORT}:{EMBEDDING_PORT}",
    ] + gpu_args + [
        "-v",
        f"{models_dir.resolve()}:/models:ro",
        EMBEDDING_IMAGE,
        "-m",
        container_model_path,
        "--embedding",
        "--alias",
        EMBEDDING_ALIAS,
        "--threads",
        "4",
        "--ctx-size",
        "512",
        "--batch-size",
        "512",
        "--host",
        "0.0.0.0",
        "--port",
        str(EMBEDDING_PORT),
    ]

    logger.info(f"Starting {EMBEDDING_CONTAINER} on port {EMBEDDING_PORT}...")
    subprocess.check_call(run_cmd)

    # Health check
    ready = False
    for _ in range(25):
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{EMBEDDING_PORT}/health", timeout=2) as resp:
                if resp.status == 200:
                    ready = True
                    break
        except Exception:
            time.sleep(1)

    if ready:
        logger.info(f"Embedding server ({EMBEDDING_ALIAS}) is healthy on port {EMBEDDING_PORT}.")
    else:
        logger.warning("Embedding server container started, waiting for health check...")


def start_vectordb() -> None:
    logger.info(f"Checking vectordb container '{VECTORDB_CONTAINER}'...")
    check = subprocess.run(["docker", "inspect", VECTORDB_CONTAINER], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if check.returncode != 0:
        logger.info(f"Starting {VECTORDB_CONTAINER}...")
        subprocess.check_call(
            [
                "docker",
                "run",
                "-d",
                "--name",
                VECTORDB_CONTAINER,
                "--restart",
                "unless-stopped",
                "-e",
                "POSTGRES_DB=mydatabase",
                "-e",
                "POSTGRES_USER=myuser",
                "-e",
                "POSTGRES_PASSWORD=mypassword",
                "-p",
                "5433:5432",
                "-v",
                "pgdata_rag:/var/lib/postgresql/data",
                VECTORDB_IMAGE,
            ]
        )
    else:
        subprocess.run(["docker", "start", VECTORDB_CONTAINER], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        logger.info(f"Vectordb container '{VECTORDB_CONTAINER}' is running.")


def start_rag_api(base_dir: Path) -> None:
    logger.info(f"Checking rag_api container '{RAG_API_CONTAINER}'...")
    subprocess.run(["docker", "rm", "-f", RAG_API_CONTAINER], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    env_path = base_dir / "config" / "librechat_env.txt"

    run_cmd = [
        "docker",
        "run",
        "-d",
        "--name",
        RAG_API_CONTAINER,
        "--restart",
        "unless-stopped",
        "-p",
        f"{RAG_PORT}:{RAG_PORT}",
        "--add-host",
        "host.docker.internal:host-gateway",
        "--link",
        f"{VECTORDB_CONTAINER}:{VECTORDB_CONTAINER}",
        "-e",
        "DB_HOST=vectordb",
        "-e",
        "DB_PORT=5432",
        "-e",
        "POSTGRES_DB=mydatabase",
        "-e",
        "POSTGRES_USER=myuser",
        "-e",
        "POSTGRES_PASSWORD=mypassword",
        "-e",
        f"RAG_PORT={RAG_PORT}",
        "--env-file",
        str(env_path),
        RAG_API_IMAGE,
    ]

    logger.info(f"Starting {RAG_API_CONTAINER} on port {RAG_PORT}...")
    subprocess.check_call(run_cmd)

    ready = False
    for _ in range(25):
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{RAG_PORT}/health", timeout=2) as resp:
                if resp.status == 200:
                    ready = True
                    break
        except Exception:
            time.sleep(1)

    if ready:
        logger.info(f"RAG API is healthy on port {RAG_PORT}.")
    else:
        logger.warning(f"RAG API started. Check 'docker logs {RAG_API_CONTAINER}'.")


def configure_librechat_rag(base_dir: Path) -> None:
    """Update config/librechat_env.txt and config/librechat.yaml with RAG parameters & supported MIME types."""
    logger.info("Configuring RAG settings in librechat environment and YAML...")
    env_file = base_dir / "config" / "librechat_env.txt"
    env_lines = env_file.read_text(encoding="utf-8").splitlines() if env_file.exists() else []

    rag_env_vars = {
        "RAG_API_URL": f"http://{RAG_API_CONTAINER}:{RAG_PORT}",
        "RAG_PORT": str(RAG_PORT),
        "EMBEDDINGS_PROVIDER": "openai",
        "RAG_OPENAI_BASEURL": f"http://host.docker.internal:{EMBEDDING_PORT}/v1",
        "RAG_OPENAI_API_KEY": "not-needed",
        "EMBEDDINGS_MODEL": EMBEDDING_ALIAS,
        "CHUNK_SIZE": "500",
        "CHUNK_OVERLAP": "50",
        "RAG_CHECK_EMBEDDING_CTX_LENGTH": "false",
    }

    env_dict = {}
    for line in env_lines:
        if "=" in line and not line.strip().startswith("#"):
            k, v = line.split("=", 1)
            env_dict[k.strip()] = v.strip()

    env_dict.update(rag_env_vars)

    new_env_content = "\n".join(f"{k}={v}" for k, v in env_dict.items()) + "\n"
    env_file.write_text(new_env_content, encoding="utf-8")

    # Update config/librechat.yaml with agents interface & fileConfig for PDF, TXT, CSV, EPUB
    yaml_file = base_dir / "config" / "librechat.yaml"
    import yaml

    with yaml_file.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}

    data["interface"] = {
        "agents": {
            "use": True,
            "create": True,
        }
    }

    supported_mimes = [
        "application/pdf",
        "text/.*",
        "text/csv",
        "application/epub.*",
        "application/json",
        "application/vnd.openxmlformats-officedocument.*",
        "application/vnd.oasis.opendocument.*",
        "image/.*",
    ]

    data["fileConfig"] = {
        "serverFileSizeLimit": 250,
        "fileContextSizeLimit": 250,
        "text": {
            "supportedMimeTypes": [
                "application/pdf",
                "text/.*",
                "text/csv",
                "application/epub.*",
                "application/json",
            ]
        },
        "endpoints": {
            "agents": {
                "fileLimit": 20,
                "fileSizeLimit": 250,
                "totalSizeLimit": 500,
                "supportedMimeTypes": supported_mimes,
            },
            "default": {
                "fileSizeLimit": 250,
                "totalSizeLimit": 500,
                "supportedMimeTypes": supported_mimes,
            },
        },
    }

    with yaml_file.open("w", encoding="utf-8") as f:
        yaml.dump(data, f, default_flow_style=False, sort_keys=False)

    logger.info("librechat.yaml updated with Agents interface and PDF/TXT/CSV/EPUB support.")


def setup_rag(base_dir: Path) -> None:
    logger.info("==========================================")
    logger.info("Setting up Knowledge Base RAG & Embeddings")
    logger.info("==========================================")
    build_rag_api_image(base_dir)
    model_path = ensure_embedding_model(base_dir)
    configure_librechat_rag(base_dir)
    start_llama_embedding(base_dir, model_path)
    start_vectordb()
    start_rag_api(base_dir)

    # Re-link and restart LibreChat with rag_api
    logger.info("Re-connecting LibreChat to rag_api...")
    import run_librechat

    run_librechat.start_librechat(base_dir)
    logger.info("Knowledge Base RAG successfully configured and active.")


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    setup_rag(base_dir)


if __name__ == "__main__":
    main()
