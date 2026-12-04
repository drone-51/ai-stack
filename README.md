# AI Stack

A fully self-hosted, containerized local AI platform combining **LibreChat** with **llama.cpp** inference, automated host capability detection, and an optional **RAG** (Retrieval-Augmented Generation) knowledge base with vector database and local embeddings.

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

**AI Stack** automates the deployment of a private, production-grade conversational AI workstation. It automatically analyzes host hardware (CPU cores, RAM capacity, GPU drivers including NVIDIA, AMD ROCm, and Apple Silicon) to calculate optimal thread and context parameters for local LLM inference via `llama.cpp`, and orchestrates LibreChat as the unified chat interface for both local and cloud models.

---

## Key Features

- **Automated Host Profiling**: Detects CPU architecture, core counts, RAM, storage, and GPUs (NVIDIA, AMD ROCm, Apple Silicon Asahi/AGX, PCI devices), saving runtime parameters to `config/server-config.yaml`.
- **Dynamic Inference Tuning**: Automatically calculates optimal CPU threads, context sizes (`--ctx-size`), and batch sizes (`--batch-size`) according to available system resources.
- **LibreChat Web UI**: Enterprise-grade multi-model chat interface with chat history, presets, artifacts, agents, and support for multimodal and local models.
- **Turnkey Local RAG**: Integrated document question-answering pipeline using `bge-small-en-v1.5` embeddings, `pgvector` vector store, and LibreChat's RAG API (supporting PDF, TXT, CSV, EPUB, JSON, DOCX).
- **Multi-Provider Ready**: Pre-configured support for local inference (`llama.cpp`) alongside external APIs (OpenAI, Anthropic, Google Gemini, DeepSeek, Qwen, xAI, Groq, Mistral, Perplexity, OpenRouter).
- **Lifecycle Management**: Dedicated scripts to install, start, stop, and cleanly purge all containers, images, volumes, and caches.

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
- **Docker** (version 20.10+ with Docker Compose / BuildKit enabled)
- **Python 3.9+** with `python3-venv`
- **Git**
- **Internet connection** for downloading dependencies, base images, and embedding models.

---

## Project Structure

```
ai-stack/
├── config/
│   ├── dependencies.yaml     # Git repos & tags for LibreChat and llama.cpp
│   ├── librechat.yaml        # LibreChat endpoints, models, & file limits
│   ├── librechat_env.txt     # LibreChat environment & secrets configuration
│   └── server-config.yaml    # Generated system capability snapshot
├── dependencies/             # Cloned submodules (LibreChat, llama.cpp)
├── logs/
│   └── install.log           # Timestamped execution log
├── models/
│   ├── *.gguf                # User-supplied GGUF LLM models
│   └── embeddings/           # Downloaded embedding models (e.g. bge-small)
├── clone_deps.py             # Clones dependencies defined in YAML
├── delete.py                 # Full teardown and reset script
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

Place at least one `.gguf` language model in the `models/` directory:

```bash
mkdir -p models
# Example: Download or copy any compatible GGUF model into models/
# e.g., cp /path/to/my-model-Q4_K_M.gguf models/
```

### 2. Run the Installer

Run the automated installer script:

```bash
python3 install.py
```

The script will automatically:
1. Create a Python virtual environment (`venv/`) and install required packages.
2. Probe system hardware (CPUs, RAM, GPUs) and generate `config/server-config.yaml`.
3. Clone specified versions of `LibreChat` and `llama.cpp`.
4. Build the `llama-server` container and launch it with tuned parameters.
5. Build the `librechat` container and start MongoDB.
6. Prompt whether to activate the local RAG knowledge base.

### 3. Open LibreChat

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
| **RAG API** | `8000` | Document processing and chunk retrieval service |
| **MongoDB** | `27017` | LibreChat conversation and user metadata store |
| **pgvector (PostgreSQL)** | `5433` (internal 5432) | Vector database for document embeddings |

---

## Model Preparation

- Any **GGUF** model format supported by `llama.cpp` works out of the box.
- Place `.gguf` files directly into `models/` or a subdirectory inside `models/`.
- `run_llama.py` automatically picks up the first `.gguf` file found and binds it to the server alias corresponding to its file name.
- To use an alternate model, replace or add the `.gguf` file in `models/` and re-run:
  ```bash
  python3 run_llama.py
  ```

---

## RAG & Knowledge Base

When RAG is enabled (via `install.py` or `python3 setup_rag.py`):

1. **Embedding Model**: Downloads `bge-small-en-v1.5-q8_0.gguf` into `models/embeddings/`.
2. **Embedding Server**: Runs a dedicated `llama-embedding` container on port `8081`.
3. **Vector Database**: Runs `pgvector` on port `5433` with persistent volume `pgdata_rag`.
4. **RAG Service**: Deploys `registry.librechat.ai/librechat-ai/librechat-rag-api-dev` on port `8000`.
5. **LibreChat Integration**: Activates the **Agents** interface and allows file attachments (`.pdf`, `.txt`, `.csv`, `.epub`, `.json`, `.docx`, images) with vector semantic search.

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
Stops and deletes all project containers, custom images, Docker volumes, cloned dependencies, generated configurations, and virtual environments, resetting the repository to a clean clone state:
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
- **`config/librechat.yaml`**: Configures chat endpoints, models, token limits, and file attachment specifications. API keys for cloud providers (OpenAI, Anthropic, Google, etc.) can be set here.
- **`config/librechat_env.txt`**: Contains authentication secrets (`JWT_SECRET`, `CREDS_KEY`), database connection strings, and RAG service URLs.
- **`config/server-config.yaml`**: Generated report detailing detected hardware (CPU models, memory totals, disk mounts, GPU specifications) used for parameter calculation.

---

## Logging & Troubleshooting

All setup and run actions are logged to both standard output and:

```
logs/install.log
```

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
If a port (e.g., 3080 or 8080) is already in use by another application on your host, edit the port variables in the respective script (`run_llama.py`, `run_librechat.py`, or `setup_rag.py`) and update `config/librechat_env.txt`.
