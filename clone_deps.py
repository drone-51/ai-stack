#!/usr/bin/env python3
"""
Dependency cloner script.
Reads config/dependencies.yaml and clones/checkouts specified repositories
and versions into their destination folders.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict

import yaml
from logger import setup_logger

logger = setup_logger("clone_deps")


def clone_or_checkout(name: str, config: Dict[str, Any], base_dir: Path) -> None:
    repo_url = config.get("repo")
    version = config.get("version")
    rel_path = config.get("path")

    if not repo_url or not rel_path:
        logger.warning(f"[{name}] Missing 'repo' or 'path' in config, skipping.")
        return

    dest_dir = base_dir / rel_path

    if not (dest_dir / ".git").is_dir():
        dest_dir.parent.mkdir(parents=True, exist_ok=True)
        logger.info(f"[{name}] Cloning {repo_url} (tag/branch: {version or 'latest'}) into {rel_path}...")
        clone_cmd = ["git", "clone"]
        if version:
            clone_cmd.extend(["--branch", str(version), "--depth", "1"])
        clone_cmd.extend([repo_url, str(dest_dir)])
        subprocess.check_call(clone_cmd)
        logger.info(f"[{name}] Successfully cloned at version {version or 'default'}.")
    else:
        logger.info(f"[{name}] Repo already exists at {rel_path}.")
        if version:
            logger.info(f"[{name}] Ensuring repository is on {version}...")
            # Check current version / HEAD tag
            current_tag = None
            try:
                current_tag = subprocess.check_output(
                    ["git", "-C", str(dest_dir), "tag", "--points-at", "HEAD"],
                    text=True,
                    stderr=subprocess.DEVNULL,
                ).strip()
            except Exception:
                pass

            if current_tag == version:
                logger.info(f"[{name}] Already on tag {version}.")
            else:
                logger.info(f"[{name}] Fetching tag {version} and checking out...")
                subprocess.check_call(
                    ["git", "-C", str(dest_dir), "fetch", "--tags", "--depth=1", "origin", "tag", str(version)]
                )
                subprocess.check_call(["git", "-C", str(dest_dir), "checkout", str(version)])
                logger.info(f"[{name}] Checked out {version}.")


def clone_dependencies(config_path: Path, base_dir: Path) -> None:
    if not config_path.is_file():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}

    deps = data.get("dependencies", {})
    if not deps:
        logger.warning(f"No dependencies defined in {config_path}")
        return

    logger.info(f"Processing {len(deps)} dependencies from {config_path.name}...")
    for dep_name, dep_info in deps.items():
        clone_or_checkout(dep_name, dep_info, base_dir)
    logger.info("All dependencies synchronized.")


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    config_path = base_dir / "config" / "dependencies.yaml"
    clone_dependencies(config_path, base_dir)


if __name__ == "__main__":
    main()
