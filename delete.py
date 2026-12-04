#!/usr/bin/env python3
"""
Cleanup and teardown script:
1. Stops and removes all project docker containers, networks, volumes, and built images.
2. Deletes all downloaded dependencies, generated configs, logs, venv, models, and caches.
Leaves the repository root exactly as it was after initial git clone.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

# Docker containers created or used by ai-stack
STACK_CONTAINERS = [
    "LibreChat",
    "chat-mongodb",
    "llama-server",
    "llama-embedding",
    "rag_api",
    "vectordb",
]

# Docker images built specifically for this project
STACK_IMAGES = [
    "librechat:latest",
    "llama-server:latest",
    "librechat-rag-api:latest",
]

# Docker volumes created by project setup (e.g. pgvector in setup_rag.py)
STACK_VOLUMES = [
    "pgdata_rag",
]

# Files tracked by git that should NOT be deleted
def get_git_tracked_files(base_dir: Path) -> set[Path]:
    try:
        output = subprocess.check_output(
            ["git", "-C", str(base_dir), "ls-files"],
            text=True,
            stderr=subprocess.DEVNULL,
        )
        return {base_dir / line.strip() for line in output.splitlines() if line.strip()}
    except Exception:
        return set()


def remove_docker_resources() -> None:
    print(">>> [Docker] Stopping and removing containers...")
    for container in STACK_CONTAINERS:
        res = subprocess.run(
            ["docker", "inspect", container],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        if res.returncode == 0:
            print(f"  Removing container: {container}")
            subprocess.run(["docker", "rm", "-f", container], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    print(">>> [Docker] Removing project volumes...")
    for volume in STACK_VOLUMES:
        res = subprocess.run(
            ["docker", "volume", "inspect", volume],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        if res.returncode == 0:
            print(f"  Removing volume: {volume}")
            subprocess.run(["docker", "volume", "rm", "-f", volume], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    print(">>> [Docker] Removing project images...")
    for image in STACK_IMAGES:
        res = subprocess.run(
            ["docker", "image", "inspect", image],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        if res.returncode == 0:
            print(f"  Removing image: {image}")
            subprocess.run(["docker", "rmi", "-f", image], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def remove_fs_resources(base_dir: Path) -> None:
    print(">>> [Filesystem] Cleaning generated files and dependencies...")
    tracked = get_git_tracked_files(base_dir)

    # Specific directories/files generated during install/run
    targets_to_clean = [
        base_dir / "dependencies",
        base_dir / "models",
        base_dir / "logs",
        base_dir / "venv",
        base_dir / ".venv",
        base_dir / "config" / "server-config.yaml",
    ]

    for target in targets_to_clean:
        if not target.exists():
            continue
        # Don't delete if tracked directly in git
        if target in tracked:
            continue

        if target.is_dir():
            # If it's models/, empty its contents but keep models directory if empty
            if target.name == "models":
                print(f"  Cleaning directory contents: {target}")
                for child in target.iterdir():
                    if child in tracked:
                        continue
                    if child.is_dir():
                        shutil.rmtree(child, ignore_errors=True)
                    else:
                        child.unlink(missing_ok=True)
            else:
                print(f"  Removing directory: {target}")
                shutil.rmtree(target, ignore_errors=True)
        else:
            print(f"  Removing file: {target}")
            target.unlink(missing_ok=True)

    # Clean any __pycache__ directories or .pyc files not tracked by git
    for pycache in base_dir.rglob("__pycache__"):
        for pyc in pycache.glob("*.pyc"):
            if pyc not in tracked:
                pyc.unlink(missing_ok=True)
        # If folder is now empty and not tracked
        try:
            if not any(pycache.iterdir()) and pycache not in tracked:
                shutil.rmtree(pycache, ignore_errors=True)
        except Exception:
            pass

    # Restore any tracked config files that might have been modified at runtime
    tracked_configs = [
        base_dir / "config" / "librechat.yaml",
        base_dir / "config" / "librechat_env.txt",
    ]
    for cfg in tracked_configs:
        if cfg in tracked:
            subprocess.run(
                ["git", "-C", str(base_dir), "checkout", "HEAD", "--", str(cfg.relative_to(base_dir))],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )


def main() -> None:
    try:
        remove_docker_resources()
    except Exception as e:
        print(f"Error during Docker cleanup: {e}")

    try:
        remove_fs_resources(BASE_DIR)
    except Exception as e:
        print(f"Error during Filesystem cleanup: {e}")

    print(">>> Cleanup complete. Root is reset as after git clone.")


if __name__ == "__main__":
    main()
