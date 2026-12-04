#!/usr/bin/env python3
"""
Launcher script that sets up environment if needed and executes
host capability recognition.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
VENV_DIR = BASE_DIR / "venv"
PYTHON_BIN = VENV_DIR / "bin" / "python"
REQUIREMENTS_FILE = BASE_DIR / "requirements.txt"


def ensure_models() -> None:
    """Ensure models directory exists; if not, create it and prompt for an initial model to copy."""
    if not MODELS_DIR.exists():
        print(f"Directory '{MODELS_DIR}' does not exist. Creating it...")
        MODELS_DIR.mkdir(parents=True, exist_ok=True)

        while True:
            try:
                model_input = input("Enter path to initial model file to copy to models: ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nModel copy skipped.")
                break

            if not model_input:
                print("No path provided. Skipping model copy.")
                break

            cleaned_path = model_input.strip("\"'")
            src_path = Path(cleaned_path).expanduser().resolve()

            if not src_path.is_file():
                print(f"File not found: '{src_path}'. Please enter a valid file path.")
                continue

            dest_path = MODELS_DIR / src_path.name
            print(f"Copying '{src_path}' to '{dest_path}'...")
            try:
                shutil.copy2(src_path, dest_path)
                print(f"Successfully copied '{src_path.name}' to '{MODELS_DIR}'.")
                break
            except Exception as e:
                print(f"Error copying file: {e}. Please try again.")


def ensure_environment() -> None:
    """Ensure venv exists and required dependencies are installed."""
    if not VENV_DIR.exists():
        print(f"Creating virtual environment in {VENV_DIR}...")
        subprocess.check_call([sys.executable, "-m", "venv", str(VENV_DIR)])

    if REQUIREMENTS_FILE.is_file():
        pip_bin = VENV_DIR / "bin" / "pip"
        print("Checking/installing requirements...")
        subprocess.check_call(
            [str(pip_bin), "install", "-q", "-r", str(REQUIREMENTS_FILE)]
        )


def main() -> None:
    # Ensure models directory exists and initial model is copied if needed
    ensure_models()

    # If running outside the dedicated venv, re-execute inside the venv
    if Path(sys.executable).resolve() != PYTHON_BIN.resolve():
        ensure_environment()
        subprocess.check_call([str(PYTHON_BIN), str(BASE_DIR / "install.py")] + sys.argv[1:])
    else:
        from logger import setup_logger
        import recognize_host
        import clone_deps
        import run_llama

        logger = setup_logger("install")

        logger.info("==========================================")
        logger.info("Starting AI-Stack Installation & Setup")
        logger.info("==========================================")

        logger.info(">>> Step 1: Recognise Localhost Capabilities")
        recognize_host.main()

        logger.info(">>> Step 2: Clone Dependencies")
        config_path = BASE_DIR / "config" / "dependencies.yaml"
        clone_deps.clone_dependencies(config_path, BASE_DIR)

        logger.info(">>> Step 3: Build & Run llama-server")
        run_llama.start_llama_server(BASE_DIR)

        logger.info(">>> Step 4: Build & Run LibreChat")
        import run_librechat
        run_librechat.start_librechat(BASE_DIR)

        # Step 5: Optional RAG setup
        print("\n--------------------------------------------------------------")
        try:
            enable_rag_prompt = input("Do you want to enable local RAG (PDF, TXT, CSV, EPUB knowledge base with local embeddings)? [Y/n]: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            enable_rag_prompt = "y"

        if enable_rag_prompt in ("", "y", "yes"):
            logger.info(">>> Step 5: Setting up Knowledge Base RAG & Embeddings")
            import setup_rag
            setup_rag.setup_rag(BASE_DIR)
        else:
            logger.info("Local RAG setup skipped by user.")

        logger.info("Installation script completed successfully.")


if __name__ == "__main__":
    main()
