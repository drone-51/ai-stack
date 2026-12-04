#!/usr/bin/env python3
"""
Start/Restart script to start all stopped ai-stack Docker containers and services
previously stopped by stop.py.
"""

from __future__ import annotations

import subprocess
import sys
import time

# Order matters: start DBs and backend servers before LibreChat
CONTAINER_START_ORDER = [
    "chat-mongodb",
    "vectordb",
    "llama-server",
    "llama-embedding",
    "rag_api",
    "LibreChat",
]


def start_containers() -> None:
    print(">>> Starting ai-stack Docker containers and services...")

    try:
        output = subprocess.check_output(
            ["docker", "ps", "-a", "--format", "{{.Names}}"],
            text=True,
            stderr=subprocess.DEVNULL,
        )
        existing = set(line.strip() for line in output.splitlines() if line.strip())
    except (subprocess.CalledProcessError, FileNotFoundError) as e:
        print(f"Error: Docker is not accessible ({e}).")
        sys.exit(1)

    started_count = 0
    for container in CONTAINER_START_ORDER:
        if container not in existing:
            continue

        try:
            status = subprocess.check_output(
                ["docker", "inspect", "-f", "{{.State.Running}}", container],
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()

            if status == "true":
                print(f"Container '{container}' is already running.")
            else:
                print(f"Starting container: {container}...")
                subprocess.run(["docker", "start", container], check=True)
                started_count += 1
                # Small grace delay between starting service and dependent services
                time.sleep(1)
        except Exception as ex:
            print(f"Error checking/starting '{container}': {ex}")

    if started_count == 0:
        print("No stopped ai-stack containers were found to start.")
    else:
        print(f"Successfully started {started_count} container(s).")


def main() -> None:
    start_containers()


if __name__ == "__main__":
    main()
