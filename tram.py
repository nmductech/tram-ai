#!/usr/bin/env python3
"""Tram AI - a small local LLM server manager for llama.cpp / Betelgeuse.

Standard library only. Run `tram.py --help` for commands.

Config:   ~/.config/tram-ai/config.json
Keys:     ~/.config/tram-ai/keys.json
API keys: path from config (default ~/llm/api-keys.txt)
"""

from __future__ import annotations

import argparse
import json
import os
import re
import secrets
import signal
import subprocess
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

HOME = Path.home()
CONFIG_DIR = HOME / ".config" / "tram-ai"
CONFIG_FILE = CONFIG_DIR / "config.json"
KEYS_FILE = CONFIG_DIR / "keys.json"

DEFAULT_CONFIG = {
    "port": 8080,
    "host": "127.0.0.1",
    "share": False,
    "slots": 1,
    "model": "qwen4-131k",
    "api_keys_file": "~/llm/api-keys.txt",
    "server_binaries": ["llama-server", "bel-server"],
    "models": [],
}


# --------------------------------------------------------------------------- config

def load_config() -> dict:
    cfg = dict(DEFAULT_CONFIG)
    try:
        cfg.update(json.loads(CONFIG_FILE.read_text(encoding="utf-8")))
    except (OSError, ValueError):
        pass
    return cfg


def save_config(**changes) -> dict:
    cfg = load_config()
    cfg.update(changes)
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    CONFIG_FILE.write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return cfg


def expand(path: str) -> Path:
    return Path(os.path.expanduser(path))


def api_keys_file(cfg: dict) -> Path:
    return expand(cfg.get("api_keys_file", "~/llm/api-keys.txt"))


# --------------------------------------------------------------------------- models

def models(cfg: dict) -> list[dict]:
    return list(cfg.get("models") or [])


def find_model(cfg: dict, model_id: str | None) -> dict | None:
    mid = model_id or cfg.get("model")
    return next((m for m in models(cfg) if m.get("id") == mid), None)


def build_command(cfg: dict, model: dict) -> list[str]:
    binary = expand(model["binary"])
    slots = max(1, int(cfg.get("slots", 1)))
    host = "0.0.0.0" if cfg.get("share") else cfg.get("host", "127.0.0.1")
    args = [str(binary), *[os.path.expanduser(str(a)) for a in model.get("args", [])]]
    if model.get("context"):
        args += ["-c", str(int(model["context"]) * slots)]
    args += ["-np", str(slots)]
    if model.get("add_server_flags", True):
        args += ["--host", host, "--port", str(cfg.get("port", 8080)),
                 "--api-key-file", str(api_keys_file(cfg))]
    return args


# --------------------------------------------------------------------------- processes

def _cmdline(pid: str) -> list[str]:
    try:
        data = (Path("/proc") / pid / "cmdline").read_bytes()
    except OSError:
        return []
    return [c.decode("utf-8", "replace") for c in data.split(b"\0") if c]


def find_process(cfg: dict, server_names: list[str] | None = None) -> tuple[int, str] | None:
    names = server_names or cfg.get("server_binaries") or ["llama-server", "bel-server"]
    port = str(cfg.get("port", 8080))
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        cmd = _cmdline(entry.name)
        if not cmd:
            continue
        if not any(Path(cmd[0]).name.startswith(n) for n in names):
            continue
        p = cmd[cmd.index("--port") + 1] if "--port" in cmd else "8080"
        if p != port:
            continue
        alias = cmd[cmd.index("--alias") + 1] if "--alias" in cmd else Path(cmd[0]).name
        return int(entry.name), alias
    return None


def health(cfg: dict, timeout: float = 3.0) -> bool:
    url = f"http://127.0.0.1:{cfg.get('port', 8080)}/health"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return r.status == 200
    except Exception:
        return False


# --------------------------------------------------------------------------- server

def start(cfg: dict, model_id: str | None) -> int:
    model = find_model(cfg, model_id)
    if not model:
        print(f"Unknown model: {model_id or cfg.get('model')}", file=sys.stderr)
        return 2
    running = find_process(cfg)
    if running:
        pid, alias = running
        if alias == model.get("name") and health(cfg):
            print(f"Already running: {alias} (pid {pid})")
            return 0
        stop(cfg)

    cwd = expand(model.get("cwd") or Path(model["binary"]).parent)
    env = dict(os.environ)
    lib = model.get("library_path")
    if lib:
        env["LD_LIBRARY_PATH"] = f"{expand(lib)}:{env.get('LD_LIBRARY_PATH', '')}".rstrip(":")
    log_dir = HOME / ".local" / "state" / "tram-ai"
    log_dir.mkdir(parents=True, exist_ok=True)
    log = open(log_dir / "server.log", "a", encoding="utf-8")
    log.write(f"\n===== {datetime.now(timezone.utc):%Y-%m-%d %H:%M:%S} start {model['id']} =====\n")
    log.flush()
    subprocess.Popen(build_command(cfg, model), cwd=str(cwd), env=env,
                     stdout=log, stderr=log, stdin=subprocess.DEVNULL,
                     start_new_session=True)
    print(f"Loading {model.get('name', model['id'])} ...")
    if wait_ready(cfg):
        print("Ready")
        return 0
    print(f"Failed to start. See {log_dir / 'server.log'}", file=sys.stderr)
    return 1


def stop(cfg: dict) -> bool:
    found = find_process(cfg)
    if not found:
        return False
    pid, _ = found
    try:
        os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        return True
    for _ in range(60):
        if not Path(f"/proc/{pid}").exists():
            return True
        time.sleep(0.5)
    try:
        os.kill(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    return True


def wait_ready(cfg: dict, timeout: int = 600) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if health(cfg):
            return True
        if not find_process(cfg):
            return False
        time.sleep(2)
    return False


# --------------------------------------------------------------------------- metrics

def gpu() -> str | None:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5).stdout.strip()
        name, used, total, util, temp = [x.strip() for x in out.splitlines()[0].split(",")]
        return f"{name} · VRAM {int(used)/1024:.1f}/{int(total)/1024:.0f} GB · {util}% · {temp}°C"
    except Exception:
        return None


def ram() -> str:
    values = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        key, value = line.split(":", 1)
        values[key] = int(value.split()[0])
    return f"{values['MemAvailable']/2**20:.1f} GB free / {values['MemTotal']/2**20:.0f} GB"


def slots(cfg: dict) -> list[dict] | None:
    if not find_process(cfg):
        return None
    req = urllib.request.Request(
        f"http://127.0.0.1:{cfg.get('port', 8080)}/slots",
        headers={"Authorization": f"Bearer {local_key()}"})
    try:
        with urllib.request.urlopen(req, timeout=3) as r:
            data = json.loads(r.read())
    except Exception:
        return None
    out = []
    for s in data:
        nt = (s.get("next_token") or [{}])[0] if s.get("next_token") else {}
        out.append({
            "id": s.get("id"),
            "n_ctx": int(s.get("n_ctx") or 0),
            "busy": bool(s.get("is_processing")),
            "used": int(s.get("n_prompt_tokens") or 0),
            "pending": int(s.get("n_prompt_tokens_processed") or 0),
            "decoded": int(nt.get("n_decoded") or 0),
        })
    return out


def status(cfg: dict) -> int:
    running = find_process(cfg)
    model = find_model(cfg, cfg.get("model"))
    if running:
        pid, alias = running
        print(f"Model:   {model.get('name', alias) if model else alias} — {'ready' if health(cfg) else 'loading'} (pid {pid})")
    else:
        print("Model:   stopped")
    print(f"Server:  {'shared' if cfg.get('share') else 'local only'} · port {cfg.get('port')} · slots {cfg.get('slots')}")
    if model:
        print(f"Context: {int(model.get('context', 0)) * int(cfg.get('slots', 1)):,} tokens total")
    if gpu():
        print(f"GPU:     {gpu()}")
    print(f"RAM:     {ram()}")
    s = slots(cfg)
    if s:
        busy = sum(1 for x in s if x["busy"])
        print(f"Slots:   {busy}/{len(s)} busy")
        for x in s:
            pct = 100 * x["used"] / x["n_ctx"] if x["n_ctx"] else 0
            print(f"  slot {x['id']}: {x['used']}/{x['n_ctx']} ({pct:.0f}%) {'busy' if x['busy'] else 'idle'}")
    return 0


# --------------------------------------------------------------------------- keys

def local_key() -> str:
    keys = load_keys()
    if not keys:
        return ""
    return keys[0]["key"]


def load_keys() -> list[dict]:
    try:
        data = json.loads(KEYS_FILE.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except (OSError, ValueError):
        return []


def save_keys(keys: list[dict]) -> None:
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    KEYS_FILE.write_text(json.dumps(keys, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    KEYS_FILE.chmod(0o600)


def sync_api_keys(cfg: dict) -> None:
    keys = load_keys()
    target = api_keys_file(cfg)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("".join(f"{k['key']}\n" for k in keys), encoding="utf-8")
    target.chmod(0o600)


def new_key() -> str:
    return "sk-" + secrets.token_hex(20)


def cmd_keys(cfg: dict, args: argparse.Namespace) -> int:
    keys = load_keys()
    if args.action in (None, "list"):
        if not keys:
            print("No keys. Add one with: tram.py keys add NAME")
            return 0
        for k in keys:
            print(f"  {k['name']:<20} created {k.get('created', '?')}  key {k['key'][:14]}…")
        return 0
    if args.action == "add":
        name = " ".join(args.name or [])
        if not name:
            print("Usage: tram.py keys add NAME", file=sys.stderr)
            return 2
        keys = [k for k in keys if k["name"] != name]
        keys.append({"name": name, "key": new_key(),
                     "created": datetime.now().strftime("%Y-%m-%d %H:%M")})
        save_keys(keys)
        sync_api_keys(cfg)
        print(f"Added '{name}'. Restart the server to apply.")
        return 0
    if args.action == "remove":
        name = " ".join(args.name or [])
        save_keys([k for k in keys if k["name"] != name])
        sync_api_keys(cfg)
        print(f"Removed '{name}'. Restart the server to apply.")
        return 0
    print("Unknown action", file=sys.stderr)
    return 2


# --------------------------------------------------------------------------- client config

def opencode_config(cfg: dict, host: str, model_id: str | None) -> dict:
    model = find_model(cfg, model_id)
    if not model:
        raise SystemExit(f"Unknown model: {model_id or cfg.get('model')}")
    key = local_key()
    return {
        "$schema": "https://opencode.ai/config.json",
        "provider": {
            "local": {
                "npm": "@ai-sdk/openai-compatible",
                "name": "Local LLM (Tram AI)",
                "options": {
                    "baseURL": f"http://{host}:{cfg.get('port', 8080)}/v1",
                    "apiKey": key or "<YOUR_API_KEY>",
                    "timeout": 900000,
                },
                "models": {
                    model["id"]: {
                        "name": model.get("name", model["id"]),
                        "tool_call": True,
                        "reasoning": True,
                        "attachment": False,
                        "modalities": {"input": ["text"], "output": ["text"]},
                        "limit": {
                            "context": int(model.get("context", 16384)) - 8192,
                            "output": 8192,
                        },
                    }
                },
            }
        },
        "model": f"local/{model['id']}",
        "small_model": f"local/{model['id']}",
        "compaction": {"background": False},
    }


# --------------------------------------------------------------------------- cli

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="tram.py", description="Local LLM server manager")
    sub = parser.add_subparsers(dest="command")

    sub.add_parser("status", help="show server, GPU, RAM and slot state")
    sub.add_parser("models", help="list configured models")

    p_start = sub.add_parser("start", help="start a model")
    p_start.add_argument("model", nargs="?")
    p_stop = sub.add_parser("stop", help="stop the server")
    p_stop.add_argument("model", nargs="?")
    p_restart = sub.add_parser("restart", help="restart a model")
    p_restart.add_argument("model", nargs="?")

    p_share = sub.add_parser("share", help="enable or disable LAN sharing")
    p_share.add_argument("value", choices=["on", "off"])

    p_slots = sub.add_parser("slots", help="show per-slot context usage")
    p_slots.add_argument("model", nargs="?")

    p_opencode = sub.add_parser("opencode", help="print an OpenCode provider config")
    p_opencode.add_argument("--host", default="127.0.0.1")
    p_opencode.add_argument("--model")

    p_keys = sub.add_parser("keys", help="manage API keys")
    p_keys.add_argument("action", nargs="?", choices=["list", "add", "remove"])
    p_keys.add_argument("name", nargs="*")

    args = parser.parse_args(argv)
    cfg = load_config()

    if args.command in (None, "status"):
        return status(cfg)
    if args.command == "models":
        for m in models(cfg):
            mark = "*" if m.get("id") == cfg.get("model") else " "
            print(f"{mark} {m['id']:<16} {m.get('name', '')}")
        return 0
    if args.command == "start":
        if args.model:
            save_config(model=args.model)
        return start(cfg, args.model)
    if args.command == "stop":
        print("Stopped" if stop(cfg) else "Server is not running")
        return 0
    if args.command == "restart":
        stop(cfg)
        if args.model:
            save_config(model=args.model)
        return start(cfg, args.model)
    if args.command == "share":
        save_config(share=(args.value == "on"))
        print("Saved. Restart the server to apply.")
        return 0
    if args.command == "slots":
        s = slots(cfg)
        if not s:
            print("Server is not running")
            return 1
        for x in s:
            pct = 100 * x["used"] / x["n_ctx"] if x["n_ctx"] else 0
            print(f"slot {x['id']}: {x['used']}/{x['n_ctx']} ({pct:.0f}%) "
                  f"{'busy' if x['busy'] else 'idle'} · decoded {x['decoded']}")
        return 0
    if args.command == "opencode":
        print(json.dumps(opencode_config(cfg, args.host, args.model), ensure_ascii=False, indent=2))
        return 0
    if args.command == "keys":
        return cmd_keys(cfg, args)
    parser.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
