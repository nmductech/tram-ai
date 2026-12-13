# Tram AI

A tiny local LLM server manager for **llama.cpp** and **Betelgeuse**.

It starts, stops, and monitors a local inference server, shows GPU/RAM/slot
usage, manages API keys, and prints an OpenCode/OpenAI-compatible client config.
Standard library only — no dependencies.

> Full model setup guide: <https://github.com/nmductech/qwen4-rtx3060-guide>

## Features

- One command to start/stop/restart a model
- Multiple model profiles with per-model arguments, binary, and library path
- Live status: GPU VRAM/utilization, system RAM, per-slot context usage
- API key management for shared servers
- LAN sharing toggle
- OpenCode provider config generator
- Works with `llama-server` and `bel-server`

## Requirements

- Linux (uses `/proc`)
- Python 3.10+
- `nvidia-smi` for GPU status (optional)
- A built `bel-server` or `llama-server`

## Install

```bash
git clone https://github.com/nmductech/tram-ai.git
cd tram-ai
install -m 755 tram.py ~/.local/bin/tram
```

## Configure

Copy the example and edit it:

```bash
mkdir -p ~/.config/tram-ai
cp examples/config.json ~/.config/tram-ai/config.json
```

`~/.config/tram-ai/config.json`:

```json
{
  "port": 8080,
  "host": "127.0.0.1",
  "share": false,
  "slots": 1,
  "model": "qwen4-131k",
  "api_keys_file": "~/llm/api-keys.txt",
  "models": [
    {
      "id": "qwen4-131k",
      "name": "Qwen4-35B-A3B · 131K",
      "binary": "~/Betelgeuse/build/bin/bel-server",
      "cwd": "~/Betelgeuse/build/bin",
      "library_path": "~/Betelgeuse/build/bin",
      "context": 131072,
      "args": [
        "-m", "~/llm/models/qwen4-official/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf",
        "--ple", "~/llm/models/qwen4-official/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf",
        "-b", "512", "-ub", "512", "-ngl", "99", "-t", "6", "-fa", "on",
        "-ctk", "q4_0", "-ctv", "q4_0", "-kvu",
        "--load-mode", "none", "--lazy-mode", "on",
        "--cache-ram", "4096", "--no-warmup", "--fit", "off",
        "--n-cpu-moe", "30", "--moe-cache-mib", "2400", "--moe-cache-cpu-share", "0",
        "--prefill-min-tokens", "4096", "--prefill-ubatch", "4096",
        "--spec-type", "draft-dflash2",
        "-md", "~/llm/models/dflash2/Qwen4-35B-A3B-DFlash2-MXFP4.gguf",
        "-ngld", "99", "-ctkd", "bf16", "-ctvd", "bf16",
        "--spec-draft-adaptive", "--spec-verify", "batched",
        "--cuda-graph-min-free-mib", "96"
      ]
    }
  ]
}
```

Notes:

- `-c` and `-np` are added automatically from `context` × `slots` and `slots`.
- `--host`, `--port`, and `--api-key-file` are added automatically.
- Set `"add_server_flags": false` on a model to manage those flags yourself.
- Paths may start with `~/`; they are expanded.

## Usage

```bash
tram status                 # server + GPU + RAM + slots
tram models                 # list profiles
tram start                  # start the selected model
tram start qwen4-512k       # start a specific profile
tram stop
tram restart
tram slots                  # per-slot context usage
tram share on|off           # listen on 0.0.0.0 for LAN clients
tram keys list
tram keys add laptop-alice
tram keys remove laptop-alice
tram opencode --host 127.0.0.1
```

`tram opencode` prints a ready-to-paste provider block for
[OpenCode](https://opencode.ai) and other OpenAI-compatible clients.

## API keys

Keys are stored in `~/.config/tram-ai/keys.json` (mode 600) and written to the
`api_keys_file` configured for the server. Restart the server after changing keys.

## Security

- Defaults to `127.0.0.1`; nothing is exposed unless you run `tram share on`.
- Always use an API key when sharing.
- The API key file contains secrets; do not commit it.

## License

MIT. See [LICENSE](LICENSE).
