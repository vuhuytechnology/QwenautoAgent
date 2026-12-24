# Model Selection

## Hardware Constraints

- **GPU:** NVIDIA GeForce RTX 5050 Laptop GPU (8151 MiB VRAM, driver 621.47)
- **CPU:** Intel Core 5 210H
- **RAM:** 16 GB
- **Inference Server:** Ollama (`D:\Ollama\app\ollama.exe`, v0.40.19)

## Selected Primary Model (MVP)

- **Model tag:** `qwen3.5:4b`
- **Target quantization:** `Q4_K_M` (recorded from `ollama show` once pull completes)
- **Base URL:** `http://localhost:11434`
- **Context window:** `8192` tokens (experimental default)
- **Temperature:** `0.1`
- **Thinking/reasoning mode:** `reasoning=False` (default for faster, cleaner structured tool calling on 4B; updated below if live verification requires change)

## Provider Abstraction

`BaseModelProvider` (`src/local_agent/models/provider.py`) decouples LangGraph orchestration from Ollama so alternative local models or remote API providers can be plugged in via `ModelFactory` without editing workflow nodes.

## Verification Notes (Measured on RTX 5050 Laptop GPU)

Verified via `ollama show qwen3.5:4b`, `ollama ps`, `nvidia-smi`, and `OllamaModelProvider.generate(...)`:

| Property | Verified Value |
|---|---|
| Model / Tag | `qwen3.5:4b` |
| Architecture / Family | `qwen35` |
| Parameter Size | `4.2B` (+ `333.51M` CLIP vision projector) |
| Quantization | `Q4_K_M` |
| Max Context Length (model) | `262144` (configured MVP budget: `8192`) |
| Ollama Capabilities | `completion`, `vision`, `tools`, `thinking` (default `true`) |
| GPU Offload (`ollama ps`) | `100% GPU`, `3.4 GB` model footprint, `CONTEXT 8192` |
| VRAM Usage (`nvidia-smi`) | `3954 MiB / 8151 MiB` used (`3957 MiB` free) |
| Cold Start Latency | `llama-server` start `66.54s` + initial prompt eval `47.58s` (~`114s` total) |
| Warm Tool Call (`reasoning=False`) | Exact `read_file({'path': 'notes.txt'})` in **`3863.14 ms`** (`281` in / `26` out / `307` total tokens) |
| Warm Tool Call (`reasoning=True`) | Exact `read_file({'path': 'notes.txt'})` in **`2924.03 ms`** (`279` in / `60` out / `339` total tokens; `133`-char `reasoning_content`) |

### Selected MVP Defaults (`configs/model.yaml`)

- **`reasoning: false`**: Produces exact native tool calls with <50% the output tokens of thinking mode (`26` vs `60`), reserving context and generation headroom on 4B/8GB VRAM.
- **`request_timeout: 180.0`**: Raised from `120.0` so cold-starting `llama-server` + initial prompt evaluation on RTX 5050 (~`114s`) does not trip a read timeout.
