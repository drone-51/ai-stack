#!/usr/bin/env python3
"""
Stop all Docker containers and services managed by the ai-stack project.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

# AI-stack known container names
STACK_CONTAINERS = [
    "LibreChat",
    "chat-mongodb",
    "llama-server",
    "llama-embedding",
    "rag_api",
    "vectordb",
]


def stop_containers() -> None:
    print(">>> Stopping ai-stack Docker containers and services...")

    # Query currently existing containers (running or stopped)
    try:
        output = subprocess.check_output(
            ["docker", "ps", "-a", "--format", "{{.Names}}"],
            text=True,
            stderr=subprocess.DEVNULL,
        )
        existing = set(line.strip() for line in output.splitlines() if line.strip())
    except (subprocess.CalledProcessError, FileNotFoundError) as e:
        print(f"Warning: Docker does not appear to be running or accessible ({e}).")
        return

    stopped_count = 0
    for container in STACK_CONTAINERS:
        if container in existing:
            # Check if running
            try:
                status = subprocess.check_output(
                    ["docker", "inspect", "-f", "{{.State.Running}}", container],
                    text=True,
                    stderr=subprocess.DEVNULL,
                ).strip()
                if status == "true":
                    print(f"Stopping container: {container}...")
                    subprocess.run(["docker", "stop", container], check=True)
                    stopped_count += 1
                else:
                    print(f"Container '{container}' is already stopped.")
            except Exception as ex:
                print(f"Error checking/stopping '{container}': {ex}")

    if stopped_count == 0:
        print("No running ai-stack containers were found.")
    else:
        print(f"Successfully stopped {stopped_count} container(s).")


def main() -> None:
    stop_containers()


if __name__ == "__main__":
    main()
