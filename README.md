# seclm_stack

Builds a private large language model (LLM) chat stack on one Ubuntu machine with an NVIDIA GPU. Nothing you type leaves your own hardware.

| Service | Runs |
| --- | --- |
| Ollama (GPU) | The chat model and the personas, on 8 GB or more of video memory |
| Ollama (CPU) | Embeddings and background jobs, so they never take video memory from the chat model |
| Open WebUI | The chat interface |
| SearXNG | Private web search for Open WebUI |

Every service listens on 127.0.0.1 only. `tailscale serve` publishes the chat interface to your tailnet over HTTPS.

## Requirements

- Ubuntu with Python 3.10 or newer
- An NVIDIA GPU with 8 GB or more of video memory, 16 GB of RAM, 60 GB of free disk
- The machine signed in to Tailscale, with HTTPS certificates turned on in the admin console under DNS

The script installs everything else, including Docker, the NVIDIA driver and container toolkit, and Tailscale itself.

## Install

```bash
./seclm_stack.py check
./seclm_stack.py install
#   browser: create the admin account at https://<machine>.<tailnet>.ts.net
#   browser: Settings > Authentication > API Keys on, then Settings > Profile > create a key
./seclm_stack.py configure
```

Add `--dry-run` to any command to see what it would do without changing anything.

## Personas

A persona is a set of instructions built over the chat model. Each `*.md` file in `personas/` becomes one, and `sec-dev` (Python security tooling) is included. The front matter sets the name and temperature, and the rest of the file is the instructions.

```
---
name: email-writer
temperature: 0.7
---
You write short, direct professional emails.
```

Rebuild after adding or editing a persona.

```bash
./seclm_stack.py personas
```

## Day to day

```bash
./seclm_stack.py status
./seclm_stack.py status --fix   # recreates Ollama if it lost the GPU
./seclm_stack.py update --check
./seclm_stack.py update
./seclm_stack.py update --rollback
./seclm_stack.py backup
./seclm_stack.py uninstall
```

Never run `docker compose down -v`. It deletes the models, chats and knowledge bases.

## Optional

- `knowledge` loads NIST SP 800-53, NIST CSF 2.0 and UFC documents into a Frameworks knowledge base. Put licensed standards you own in `~/seclm/frameworks` first.
- `acl` prints a tailnet policy that limits who can reach the chat interface.
- `training/` and `eval/` hold LoRA fine-tuning and evaluation scripts.
- With 64 GB of system RAM, `moe` adds Qwen3.6-35B-A3B through llama.cpp.
- Installs from the older two-host version: run `uninstall` on each host, then `install` on one.
