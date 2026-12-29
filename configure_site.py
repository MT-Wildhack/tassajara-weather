#!/usr/bin/env python3
"""Idempotent interactive configurator for creek_landmarks.json and local .env."""

import argparse
import ipaddress
import json
import os
import re
import secrets
import sys
from pathlib import Path
from typing import Callable, Dict, Optional

FT_PER_M = 3.28084
HEX16_RE = re.compile(r"^[0-9A-F]{16}$")

ENV_ORDER = [
    "WL_API_KEY",
    "WL_API_SECRET",
    "SYNOPTIC_TOKEN",
    "WLIP_LOCAL_IP",
    "WLIP_LOCAL_PORT",
    "UG56_LOCAL_IP",
    "NUCBOX_LOCAL_IP",
    "TZMC_DB_MODE",
    "TZMC_LOCAL_WAL",
    "TZMC_OFFLINE_TOLERANT",
    "MILESIGHT_WEBHOOK_HOST",
    "MILESIGHT_WEBHOOK_PORT",
    "MILESIGHT_WEBHOOK_TOKEN",
    "R2_ACCOUNT_ID",
    "R2_BUCKET_NAME",
    "R2_ACCESS_KEY_ID",
    "R2_SECRET_ACCESS_KEY",
]


def val_eui(raw: str) -> str:
    cleaned = re.sub(r"[:\-\s]", "", raw).upper()
    if not HEX16_RE.match(cleaned):
        raise ValueError("DevEUI must be exactly 16 hex characters (e.g., 24E124136C123456).")
    return cleaned


def val_ipv4(raw: str) -> str:
    return str(ipaddress.IPv4Address(raw.strip()))


def val_port(raw: str) -> str:
    p = int(raw.strip())
    if not (1 <= p <= 65535):
        raise ValueError("Port must be between 1 and 65535.")
    return str(p)


def val_datum_ft(raw: str) -> float:
    ft = float(raw.strip())
    if not (1.0 <= ft <= 60.0):
        raise ValueError("Bridge datum height must be between 1.0 and 60.0 ft.")
    return round(ft, 2)


def parse_env(path: Path) -> Dict[str, str]:
    data: Dict[str, str] = {}
    if not path.exists():
        return data
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("#") or "=" not in s:
            continue
        k, v = s.split("=", 1)
        data[k.strip()] = v.strip().strip('"').strip("'")
    return data


def write_env(path: Path, data: Dict[str, str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ordered_keys = list(ENV_ORDER) + [k for k in data if k not in ENV_ORDER]
    lines = [f"{k}={data[k]}" for k in ordered_keys if k in data]
    tmp = path.with_suffix(".env.tmp")
    tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    os.chmod(tmp, 0o600)
    tmp.replace(path)
    os.chmod(path, 0o600)


def prompt_val(
    label: str,
    current: str,
    validator: Optional[Callable[[str], object]] = None,
    secret: bool = False,
    allow_clear: bool = False,
):
    shown = ("*" * 8 + current[-4:]) if (secret and len(current) > 6) else (current or "<empty>")
    hint = " (Enter to keep, '-' to clear)" if allow_clear else " (Enter to keep)"
    while True:
        raw = input(f"{label} [{shown}]{hint}: ").strip()
        if raw == "":
            return current
        if allow_clear and raw == "-":
            return ""
        if validator is None:
            return raw
        try:
            return validator(raw)
        except Exception as exc:
            print(f"  Invalid input: {exc}")


def configure_landmarks(path: Path) -> None:
    print(f"\n--- 1. Creek Landmarks & Sensor DevEUIs ({path}) ---")
    if not path.exists():
        sys.exit(f"Error: {path} not found. Run from the tassajara-weather repo root.")
    cfg = json.loads(path.read_text(encoding="utf-8"))
    euis = cfg.setdefault("device_euis", {})

    euis["radar_eui"] = str(prompt_val("EM410-RDL Radar DevEUI", str(euis.get("radar_eui", "")), val_eui))
    euis["temp_eui"] = str(prompt_val("EM500-PT100 Water Temp DevEUI", str(euis.get("temp_eui", "")), val_eui))

    cur_ft = float(cfg.get("bridge_datum_ft", 15.0))
    new_ft = prompt_val("Radar height above zero-stage datum (ft)", f"{cur_ft:.2f}", val_datum_ft)
    new_ft = float(new_ft)
    cfg["bridge_datum_ft"] = round(new_ft, 2)
    cfg["bridge_datum_m"] = round(new_ft / FT_PER_M, 3)

    cal_cur = "y" if cfg.get("calibrated") else "n"
    cal_ans = input(f"Has the bridge datum been physically surveyed? (y/n) [{cal_cur}]: ").strip().lower()
    if cal_ans in ("y", "yes"):
        cfg["calibrated"] = True
    elif cal_ans in ("n", "no"):
        cfg["calibrated"] = False

    path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {path} (bridge_datum = {cfg['bridge_datum_ft']} ft / {cfg['bridge_datum_m']} m).")


def configure_env(path: Path) -> Dict[str, str]:
    print(f"\n--- 2. Local NucBox Secrets & Static IPs ({path}) ---")
    repo_root = Path.cwd().resolve()
    try:
        path.resolve().relative_to(repo_root)
        print("WARNING: Target .env path is inside the Git repo! Never commit .env to Git.")
    except ValueError:
        pass

    env = parse_env(path)
    env.setdefault("TZMC_DB_MODE", "local")
    env.setdefault("TZMC_LOCAL_WAL", "1")
    env.setdefault("TZMC_OFFLINE_TOLERANT", "1")
    env.setdefault("MILESIGHT_WEBHOOK_HOST", "0.0.0.0")

    env["WL_API_KEY"] = str(prompt_val("WeatherLink v2 API Key", env.get("WL_API_KEY", ""), secret=True))
    env["WL_API_SECRET"] = str(prompt_val("WeatherLink v2 API Secret", env.get("WL_API_SECRET", ""), secret=True))
    env["SYNOPTIC_TOKEN"] = str(prompt_val("Synoptic Token (optional)", env.get("SYNOPTIC_TOKEN", ""), secret=True, allow_clear=True))

    env["NUCBOX_LOCAL_IP"] = str(prompt_val("GMKtec NucBox G3 Plus static IP", env.get("NUCBOX_LOCAL_IP", "192.168.1.40"), val_ipv4))
    env["UG56_LOCAL_IP"] = str(prompt_val("Milesight UG56-915M static IP", env.get("UG56_LOCAL_IP", "192.168.1.41"), val_ipv4))
    env["WLIP_LOCAL_IP"] = str(prompt_val("Davis WeatherLinkIP (6555) static IP", env.get("WLIP_LOCAL_IP", "192.168.1.50"), val_ipv4))
    env["WLIP_LOCAL_PORT"] = str(prompt_val("Davis 6555 TCP port", env.get("WLIP_LOCAL_PORT", "22222"), val_port))
    env["MILESIGHT_WEBHOOK_PORT"] = str(prompt_val("Milesight webhook listener port", env.get("MILESIGHT_WEBHOOK_PORT", "8090"), val_port))

    cur_tok = env.get("MILESIGHT_WEBHOOK_TOKEN", "")
    if not cur_tok or cur_tok.startswith("replace_with"):
        cur_tok = secrets.token_hex(16)
        print("  (Generated a fresh 32-char webhook token; press Enter to accept it.)")
    env["MILESIGHT_WEBHOOK_TOKEN"] = str(prompt_val("MILESIGHT_WEBHOOK_TOKEN", cur_tok, secret=True))

    print("\n  -- Cloudflare R2 Sync (optional now; Enter to skip until R2 bucket is created) --")
    env["R2_ACCOUNT_ID"] = str(prompt_val("Cloudflare R2 Account ID", env.get("R2_ACCOUNT_ID", ""), allow_clear=True))
    env["R2_BUCKET_NAME"] = str(prompt_val("Cloudflare R2 Bucket Name", env.get("R2_BUCKET_NAME", "tassajara-weather-data")))
    env["R2_ACCESS_KEY_ID"] = str(prompt_val("R2 Edge Access Key ID (tzmc-edge-rw)", env.get("R2_ACCESS_KEY_ID", ""), secret=True, allow_clear=True))
    env["R2_SECRET_ACCESS_KEY"] = str(prompt_val("R2 Edge Secret Access Key (tzmc-edge-rw)", env.get("R2_SECRET_ACCESS_KEY", ""), secret=True, allow_clear=True))

    write_env(path, env)
    print(f"Saved {path} with permissions 600.")
    return env


def main() -> None:
    ap = argparse.ArgumentParser(description="Interactive site configurator for tassajara-weather.")
    ap.add_argument("--landmarks", default="data/creek_landmarks.json")
    ap.add_argument("--env-file", default="/opt/tassajara-weather/.env")
    ap.add_argument("--skip-landmarks", action="store_true")
    ap.add_argument("--skip-env", action="store_true")
    args = ap.parse_args()

    if not args.skip_landmarks:
        configure_landmarks(Path(args.landmarks))
    env: Dict[str, str] = {}
    if not args.skip_env:
        env = configure_env(Path(args.env_file))

    if env:
        ug56 = env["UG56_LOCAL_IP"]
        nuc = env["NUCBOX_LOCAL_IP"]
        port = env["MILESIGHT_WEBHOOK_PORT"]
        subnet = ".".join(nuc.split(".")[:3]) + ".0/24"
        print("\n--- Next Steps on the NucBox & UG56-915M ---")
        print("1. Apply firewall rules on the NucBox:")
        print(f"   sudo ufw allow from {subnet} to any port 22 proto tcp")
        print(f"   sudo ufw allow from {subnet} to any port 8501 proto tcp")
        print(f"   sudo ufw allow from {ug56} to any port {port} proto tcp")
        print("2. In UG56-915M Web UI -> Application -> HTTP Integration:")
        print(f"   Uplink URL:    http://{nuc}:{port}/milesight/uplink")
        print(f"   Custom Header: X-TZMC-Token: {env['MILESIGHT_WEBHOOK_TOKEN']}")
        print("3. Enable/restart TZMC services and timers:")
        print("   sudo systemctl restart tzmc-stream-gauge.service tzmc-dashboard.service")
        print("   sudo systemctl enable --now tzmc-pipeline.timer tzmc-gauge-sync.timer tzmc-backup.timer tzmc-retrain.timer")


if __name__ == "__main__":
    main()
