# AI Stack

A fully self-hosted, containerized local AI platform combining **LibreChat** with **llama.cpp** inference, automated host capability detection, and an optional **RAG** (Retrieval-Augmented Generation) knowledge base with vector database and local embeddings.

Llegeix aquest document en [català](README-CAT.md).

---

## Table of Contents

- [Overview](#overview)
- [Key Features](#key-features)
- [System Architecture](#system-architecture)
- [Prerequisites](#prerequisites)
- [Project Structure](#project-structure)
- [Quick Start](#quick-start)
- [Service Endpoints](#service-endpoints)
- [Model Preparation](#model-preparation)
- [RAG & Knowledge Base](#rag--knowledge-base)
- [Management Scripts](#management-scripts)
- [Configuration](#configuration)
- [Logging & Troubleshooting](#logging--troubleshooting)

---

## Overview

**AI Stack** automates deployment of a local conversational AI stack using LibreChat, `llama.cpp`, and Docker. It records host CPU, memory, storage, and GPU information, then starts a local GGUF model server and the LibreChat interface. GPU information is collected for several vendors, but the current model-server build uses NVIDIA CUDA when an NVIDIA GPU is detected and CPU otherwise.

---

## Key Features

- **Automated Host Profiling**: Detects CPU architecture, core counts, RAM, storage, and available GPU details, saving a snapshot to `config/server-config.yaml`.
- **Inference Parameters**: Selects CPU thread counts from detected core counts. The current server configuration uses a fixed 256,000-token context and batch size of 2,048; these values can require substantial memory and may need adjustment for smaller hosts.
- **LibreChat Web UI**: Enterprise-grade multi-model chat interface with chat history, presets, artifacts, agents, and support for multimodal and local models.
- **Optional Local RAG**: Can configure LibreChat's Agents interface, an embedding server, `pgvector`, and a RAG API. Actual document parsing support depends on the RAG API image.
- **Provider Configuration**: The generated LibreChat configuration includes a local `llama.cpp` endpoint. Other providers require configuration in LibreChat; they are not provisioned automatically by this installer.
- **Lifecycle Management**: Dedicated scripts to install, start, stop, and remove stack resources. The teardown script deletes Docker volumes and their data; review its behavior before using it.

---

## System Architecture

```
                                  +-----------------------+
                                  |      Web Browser      |
                                  | (http://localhost:3080)|
                                  +-----------+-----------+
                                              |
                                              v
+-----------------------------------------------------------------------------------+
| Docker Network / Host                                                             |
|                                                                                   |
|  +--------------------+        +--------------------+        +-----------------+  |
|  |     LibreChat      |------->|     MongoDB        |        |  External APIs  |  |
|  |    (Port 3080)     |        |   (Port 27017)     |        | (OpenAI, Claude,|  |
|  +----+----------+----+        +--------------------+        |  DeepSeek, etc.)|  |
|       |          |                                           +--------+--------+  |
|       |          |                                                    ^           |
|       |          +----------------------------------------------------+           |
|       v                                                                           |
|  +--------------------+         +--------------------+                            |
|  |    llama-server    |         |      rag_api       |                            |
|  |    (Port 8080)     |         |    (Port 8000)     |                            |
|  |   [Local GGUF]     |         +----+----------+----+                            |
|  +--------------------+              |          |                                 |
|                                      v          v                                 |
|                        +------------------+  +------------------+                 |
|                        | llama-embedding  |  |     vectordb     |                 |
|                        |   (Port 8081)    |  | (pgvector:5433)  |                 |
|                        +------------------+  +------------------+                 |
+-----------------------------------------------------------------------------------+
```

---

## Prerequisites

Ensure the following tools are installed on your host machine:

- **Linux** (x86_64 or aarch64 / ARM64)
- **Docker Engine** with the `docker` CLI available to your user and the daemon running. Docker Compose is not used by these scripts.
- **Python 3.9+** with `python3-venv`
- **Git**
- **Internet connection** for downloading dependencies, base images, and embedding models.

For NVIDIA acceleration, install compatible NVIDIA drivers and the NVIDIA Container Toolkit so Docker can run containers with `--gpus all`. Other detected GPU vendors currently use the CPU llama.cpp image.

---

## Project Structure

```
ai-stack/
├── config/
│   ├── dependencies.yaml     # Required: Git repos, optional refs, and destination paths
│   ├── librechat.yaml        # Generated LibreChat endpoint and file settings
│   ├── librechat_env.txt     # Generated LibreChat environment and secrets
│   └── server-config.yaml    # Generated system capability snapshot
├── dependencies/             # Cloned submodules (LibreChat, llama.cpp)
├── logs/
│   └── install.log           # Timestamped execution log
├── models/
│   ├── *.gguf                # User-supplied GGUF LLM models
│   └── embeddings/           # Downloaded embedding models (e.g. bge-small)
├── clone_deps.py             # Clones dependencies defined in YAML
├── delete.py                 # Removes stack resources and local generated files
├── install.py                # Main end-to-end setup script
├── logger.py                 # Standardized logger configuration
├── recognize_host.py         # Hardware & operating system discovery
├── requirements.txt          # Python dependencies (pyyaml, psutil)
├── run_librechat.py          # Builds and starts LibreChat & MongoDB
├── run_llama.py              # Builds and starts llama-server
├── setup_rag.py              # Deploys embeddings, pgvector, & LibreChat RAG
├── start.py                  # Starts stopped containers in dependency order
└── stop.py                   # Stops all running stack containers
```

---

## Quick Start

### 1. Place a GGUF Model

Download [LFM2.5-350M-Q4_K_M.gguf](https://huggingface.co/LiquidAI/LFM2.5-350M-GGUF/resolve/main/LFM2.5-350M-Q4_K_M.gguf?download=true) (about 229 MB) into the `models/` directory:

```bash
mkdir -p models
curl -L 'https://huggingface.co/LiquidAI/LFM2.5-350M-GGUF/resolve/main/LFM2.5-350M-Q4_K_M.gguf?download=true' \
  -o models/LFM2.5-350M-Q4_K_M.gguf
```

Review the model repository's license before use; model weights may have terms separate from this project's license.

### 2. Configure Dependencies

The installer expects `config/dependencies.yaml`, but this file is not included in this checkout. Create it before installing:

```yaml
dependencies:
  llama.cpp:
    repo: https://github.com/ggml-org/llama.cpp.git
    path: dependencies/llama.cpp
  LibreChat:
    repo: https://github.com/danny-avila/LibreChat.git
    path: dependencies/LibreChat
```

The `version` field is optional. If omitted, Git clones each repository's default branch; for repeatable builds, set `version` to a compatible tag or branch under each dependency.

### 3. Run the Installer

Run the automated installer from the repository root:

```bash
python3 install.py
```

Use `python3 install.py`, not `./install`; this repository provides `install.py` and does not include an `install` executable.

The script will automatically:
1. Create a Python virtual environment (`venv/`) and install required packages.
2. Probe system hardware (CPUs, RAM, GPUs) and generate `config/server-config.yaml`.
3. Clone the repositories and refs specified in `config/dependencies.yaml`.
4. Build the `llama-server` container and launch it with tuned parameters.
5. Build the `librechat` container and start MongoDB.
6. Prompt whether to activate the optional local RAG services. This downloads an embedding model and starts additional Docker containers.

The generated LibreChat config defaults to model alias `LFM2-350M-Q4_K_M`, while the server alias is the selected GGUF filename stem. For example, `LFM2.5-350M-Q4_K_M.gguf` uses alias `LFM2.5-350M-Q4_K_M`. Make `models.default` and `titleModel` in `config/librechat.yaml` match the selected model's exact stem, then restart LibreChat.

### 4. Open LibreChat

Once initialized, navigate to:

```
http://localhost:3080
```

Register an administrator account on first login to start chatting.

---

## Service Endpoints

| Service | Port | Description |
|---|---|---|
| **LibreChat Web UI** | `3080` | Primary chat application frontend and API |
| **llama-server** | `8080` | Local OpenAI-compatible LLM inference server |
| **llama-embedding** | `8081` | Local OpenAI-compatible text embedding server |
| **RAG API** | `8000` | Optional document processing and retrieval service |
| **MongoDB** | `27017` | LibreChat conversation and user metadata store |
| **pgvector (PostgreSQL)** | `5433` (internal 5432) | Vector database for document embeddings |

---

## Model Preparation

- Any **GGUF** model format supported by `llama.cpp` can be used, subject to model compatibility and available system memory.
- Place `.gguf` files directly into `models/` or a subdirectory inside `models/`.
- `run_llama.py` selects a `.gguf` file and derives the server alias from its filename. If multiple models are present, selection order is not explicitly configured; check `logs/install.log` for the selected model.
- LibreChat's generated config defaults to alias `LFM2-350M-Q4_K_M`. Update `models.default` and `titleModel` in `config/librechat.yaml` to match the selected model filename stem exactly.
- To switch models, keep the desired GGUF file in `models/`, then rerun:
  ```bash
  python3 run_llama.py
  ```

---

## RAG & Knowledge Base

When RAG is enabled (via `install.py` or `python3 setup_rag.py`):

1. **Embedding Model**: Downloads `bge-small-en-v1.5-q8_0.gguf` into `models/embeddings/`.
2. **Embedding Server**: Runs a dedicated `llama-embedding` container on port `8081`.
3. **Vector Database**: Runs `pgvector` on port `5433` with persistent volume `pgdata_rag`.
4. **RAG Service**: Runs the `librechat-rag-api:latest` image on port `8000`. If `dependencies/rag-api/Dockerfile` exists, the installer builds this image; otherwise the image must already exist locally under that name. No remote image registry is configured in the script.
5. **LibreChat Integration**: Enables the **Agents** interface and configures MIME allow-lists for common document and image types. Actual parsing support depends on the RAG API image.

---

## Management Scripts

All management tasks are automated through standalone Python scripts:

### Start All Services
Starts all stack containers in dependency order:
```bash
python3 start.py
```

### Stop All Services
Stops all active stack containers without removing data:
```bash
python3 stop.py
```

### Full Teardown & Reset
Stops and removes the stack's named containers, project images, and `pgdata_rag` volume. It also removes cloned dependencies, logs, virtual environments, and the generated host config. Tracked LibreChat config files are restored from Git; untracked config files may remain:

**Destructive:** this removes local model files in `models/` (including user-supplied GGUF files) and permanently deletes RAG database data in `pgdata_rag`. It also discards changes to tracked LibreChat config files by restoring them from `HEAD`. Back up anything you need before running it.

```bash
python3 delete.py
```

### Component-Specific Scripts
- **Inspect Hardware**:
  ```bash
  python3 recognize_host.py
  ```
- **Sync Dependencies**:
  ```bash
  python3 clone_deps.py
  ```
- **Restart llama-server**:
  ```bash
  python3 run_llama.py
  ```
- **Restart LibreChat & MongoDB**:
  ```bash
  python3 run_librechat.py
  ```
- **Setup or Reconfigure RAG**:
  ```bash
  python3 setup_rag.py
  ```

---

## Configuration

- **`config/dependencies.yaml`**: Configures remote repositories, target versions/tags, and destination directories for dependencies.
- **`config/librechat.yaml`**: Generated with the local chat endpoint, model settings, and file attachment specifications. Configure additional providers and credentials through LibreChat or its supported environment settings; they are not set up by default.
- **`config/librechat_env.txt`**: Contains authentication secrets (`JWT_SECRET`, `CREDS_KEY`), database connection strings, and RAG service URLs.
- **`config/server-config.yaml`**: Generated report detailing detected hardware (CPU models, memory totals, disk mounts, GPU specifications) used for parameter calculation.

---

## Logging & Troubleshooting

Scripts that initialize the project logger write to standard output and append to:

```
logs/install.log
```

Virtual-environment creation and dependency installation happen before the logger is initialized, so failures in those steps may only appear in the terminal.

### Install Failures

- Run `python3 install.py` from the repository root; `./install` is not present in this checkout.
- Confirm `config/dependencies.yaml` exists and contains repository URLs and destination paths as shown in [Quick Start](#quick-start).
- Review the most recent install output with `tail -n 80 logs/install.log`. If the log ends at **Step 2: Clone Dependencies**, check Git connectivity and the dependency manifest. Later build failures are commonly reported by Docker in the terminal and container build output.
- Check Docker access with `docker info`. If this reports a permission or daemon error, start Docker and ensure your user can access its socket.
- If model startup fails, confirm that at least one `.gguf` file is in `models/` and that the host has enough memory for the configured model and context size.

### Container Status & Logs
```bash
# View running status
docker ps

# Check logs of specific services
docker logs -f LibreChat
docker logs -f llama-server
docker logs -f rag_api
docker logs -f llama-embedding
```

### Port Conflicts
If a port (e.g., 3080 or 8080) is already in use, change the corresponding port constant in `run_llama.py`, `run_librechat.py`, or `setup_rag.py`. Also update dependent URLs and environment settings where needed, then recreate the affected containers.

### Network Exposure

This stack is intended for local use, not as a hardened public deployment. MongoDB is started with authentication disabled and its port is published on the host. Do not expose the stack's ports to untrusted networks without adding appropriate network restrictions and authentication.
