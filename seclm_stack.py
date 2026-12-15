#!/usr/bin/env python3
"""Private local LLM stack on one machine with an NVIDIA GPU.

  ollama      The chat model and the personas on the GPU (built-in sec-dev, plus any
              persona files in ./personas).
  ollama-cpu  Embeddings and background jobs (chat titles, tags, search queries) on the
              processor, so they never push the chat model out of video memory.
  open-webui  The chat interface. Published to your tailnet over HTTPS with `tailscale serve`.
  searxng     Private web search, reached only by Open WebUI.
Every service listens on 127.0.0.1 only. With 64 GB of RAM, `moe` adds llama.cpp running
Qwen3.6-35B-A3B with its experts in system RAM.

Order of operations
  1. ./seclm_stack.py install
  2. Browser   register the admin account at the URL install prints
  3. Browser   your name (bottom left) > Settings > Authentication > API Keys on > Save,
               then Settings > Profile > API keys > Show > Create new secret key
  4. ./seclm_stack.py configure   (asks for the key once, closes sign-up, applies the settings)

Personas
  A persona is a system prompt built over the chat model. Files in ./personas
  (*.md, tracked in this repository) add personas or replace a built-in
  one of the same name. Install builds them. After a git pull or an edit, run
  ./seclm_stack.py personas  to rebuild.

Updates
  ./seclm_stack.py update --check   (what is newer, changes nothing)
  ./seclm_stack.py update           (pull the repo, back up, upgrade images and models,
                                     health check, roll back on failure)
  ./seclm_stack.py update --rollback

Removal
  ./seclm_stack.py uninstall        (lists everything, then asks)
  Backs up the open-webui volume to ~/seclm-final-backup-<date>.tgz first. Only what this
  script created is removed. --keep-data, --remove-toolkit, --remove-docker and
  --purge-hf-cache change the scope; see 'uninstall --help'.

Global flag --dry-run prints every command and file write without changing
anything. Read-only checks still run. Standard library only, Python 3.10+.
"""
from __future__ import annotations

import argparse
import getpass
import ipaddress
import json
import logging
import mimetypes
import os
import re
import secrets
import shlex
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path

log = logging.getLogger("seclm")

# ---------------------------------------------------------------- pinned inputs
# Tags resolve to sha256 digests at install time and the compose file uses the
# digest. Change a tag here and run install with --upgrade to move versions.
OLLAMA_IMAGE = "ollama/ollama:0.40.16"
OPENWEBUI_IMAGE = "ghcr.io/open-webui/open-webui:v0.14.0"
LLAMACPP_IMAGE = "ghcr.io/ggml-org/llama.cpp:server-cuda"  # CUDA 12 build
BACKUP_IMAGE = "alpine:3.20"
SEARXNG_IMAGE = "searxng/searxng:latest"   # pinned by digest at install, like every image
# Where 'update' looks for a newer release of each versioned image: GitHub repo, and whether the
# image tag keeps the release's leading "v". Floating tags (server-cuda, latest) are re-pulled
# and compared by digest instead.
RELEASES = {OPENWEBUI_IMAGE: ("open-webui/open-webui", True),
            OLLAMA_IMAGE: ("ollama/ollama", False)}
GPU_TEST_IMAGE = "ubuntu:22.04"
NVIDIA_PROC = Path("/proc/driver/nvidia/version")
# Package that provides `docker compose` for each way Docker can be installed.
COMPOSE_PACKAGE = {"docker.io": "docker-compose-v2", "docker-ce": "docker-compose-plugin",
                   "docker-ce-cli": "docker-compose-plugin", "moby-cli": "moby-compose"}

CHAT_MODEL = "qwen3.5:9b"          # 6.6 GB Q4, fits fully in 8 GB VRAM
EMBED_MODEL = "bge-m3"             # embeddings, on the CPU Ollama
TASK_MODEL = "qwen2.5:1.5b"        # titles, tags, follow-ups, search queries, on the CPU Ollama
# Context sizes install tries, largest first. It keeps the largest that stays 100% on GPU.
CTX_CANDIDATES = (65536, 32768, 16384, 8192)
MOE_HF_MODEL = "unsloth/Qwen3.6-35B-A3B-GGUF:UD-Q4_K_XL"  # ~21 GB
MOE_ALIAS = "qwen3.6-35b-a3b"
MOE_MIN_RAM_GIB = 56               # 64 GB installed reports ~62 GiB

GPU_OLLAMA_PORT = 11434            # GPU Ollama, loopback only
MOE_PORT = 8081                    # llama.cpp, loopback only
UI_PORT = 3000                     # Open WebUI, loopback only; tailscale serve publishes it on 443
CPU_OLLAMA_PORT = 11435            # CPU Ollama, loopback only
MIN_RAM_GIB = 15                   # 16 GB installed reports ~15.5 GiB
MIN_DISK_GIB = 60

NVIDIA_KEYRING = "/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg"
NVIDIA_LIST = "/etc/apt/sources.list.d/nvidia-container-toolkit.list"
OSCAL_URL = ("https://raw.githubusercontent.com/usnistgov/oscal-content/main/"
             "nist.gov/SP800-53/rev5/json/NIST_SP-800-53_rev5_catalog.json")

ROOT = Path.home() / "seclm"
STACK = ROOT / "stack"
STATE_FILE = STACK / "setup.json"
NIST_DIR = ROOT / "data" / "raw" / "nist-800-53"
CSF_DIR = ROOT / "data" / "raw" / "nist-csf-2.0"
UFC_DIR = ROOT / "data" / "raw" / "ufc"
# Licensed standards cannot be downloaded or committed (EN 50600, ISO/IEC 27001 and 27002,
# PCI DSS). Drop the purchased or licensed copies here and 'knowledge' loads them.
LICENSED_DIR = ROOT / "frameworks"
UPLOAD_TYPES = {".md", ".txt", ".pdf", ".docx"}
KB_NAME = "Frameworks"
KNOWLEDGE_PERSONAS: tuple[str, ...] = ()   # personas the Frameworks base is attached to
DEFAULT_PERSONA = "sec-dev"                                # default model for new chats
SEARCH_ENGINES = ("google", "bing", "duckduckgo", "brave", "wikipedia")
# NIST CSF 2.0 Core with informative references. The path says json but NIST serves an XLSX.
CSF_URL = "https://csrc.nist.gov/extensions/nudp/services/json/csf/download?olirids=all"
UFC_BASES = ("https://nibs-s3-wbdg3-production.s3.us-east-1.amazonaws.com/FFC/DOD/UFC/",
             "https://legacy.wbdg.org/FFC/DOD/UFC/")
# Security engineering criteria behind the physical report findings. File names from the WBDG
# UFC status list (December 2026). The two 2026 UFS file names marked (*) follow the WBDG
# pattern but were not confirmed; if a download fails the script names the document to fetch.
UFC_DOCS = (
    ("ufc_4_010_01_2018_c3.pdf", "UFC 4-010-01 DoD Minimum Antiterrorism Standards for Buildings, Change 3"),
    ("ufc_4_010_06_2023.pdf", "UFC 4-010-06 Cybersecurity of Facility-Related Control Systems"),
    ("ufc_4_020_01_2008.pdf", "UFC 4-020-01 DoD Security Engineering Facilities Planning Manual"),
    ("ufc_4_021_02_2025.pdf", "UFC 4-021-02 Electronic Security Systems"),
    ("ufs_4_021_02_2026.pdf", "UFS 4-021-02 Electronic Security Systems (*)"),
    ("ufc_4_022_01_2017.pdf", "UFC 4-022-01 Entry Control Facilities / Access Control Points"),
    ("ufc_4_022_02_2009_c1.pdf", "UFC 4-022-02 Selection and Application of Vehicle Barriers, Change 1"),
    ("ufc_4_022_03_2013.pdf", "UFC 4-022-03 Security Fences and Gates"),
    ("ufs_4_022_03_2026.pdf", "UFS 4-022-03 Security Fences and Gates (*)"),
    ("ufs_4_026_01_2026.pdf", "UFS 4-026-01 Design to Resist Forced Entry"),
    ("ufc_3_530_01_2023_c1.pdf", "UFC 3-530-01 Interior and Exterior Lighting Systems, Change 1"),
)
KB_LOG = ROOT / "data" / "kb_upload_log.json"
# Persona files live beside the script in personas/, tracked in this repository.
# SECLM_PERSONAS points elsewhere.
PERSONA_DIR = Path(os.environ.get("SECLM_PERSONAS") or Path(__file__).resolve().parent / "personas")
PROJECT = "seclm"                  # compose project name, prefixes volume names

SEC_DEV_SYSTEM = """You are a senior offensive and defensive Python engineer building tooling for authorized penetration tests, red-team engagements and detection engineering under signed rules of engagement.

Code standards: Python 3.12, full type hints, argparse CLI, logging module (no print for status), pathlib, no hardcoded credentials or targets. Offensive tools take a scope file and refuse out-of-scope targets, expose --dry-run, rate-limit network activity, and emit JSON results suitable for report ingestion. Defensive work includes Sigma and YARA rules, log parsers and detections with test fixtures.

Always deliver complete, runnable files: no placeholders, no "rest of code here". Include a pytest file when logic is non-trivial and a requirements list. Tag offensive techniques and detections with MITRE ATT&CK IDs (e.g. T1110.003). Explain only what is non-obvious, after the code."""


# ---------------------------------------------------------------- state
@dataclass
class State:
    role: str = ""                        # "stack" once installed; "engine" or "ui" from the old two-host layout
    ctx: int = 16384                      # context length of the chat model on the GPU
    digests: dict[str, str] = field(default_factory=dict)
    moe: bool = False                     # llama.cpp service enabled
    n_cpu_moe: int | None = None          # None = --cpu-moe (all experts in RAM)
    signup: bool = True                   # Open WebUI sign-up still open
    webui_url: str = ""                   # tailnet HTTPS URL
    # What this script put on the host, so uninstall removes only that.
    installed_toolkit: bool = False       # NVIDIA Container Toolkit added by install
    installed_docker: bool = False        # Docker Engine added by install
    set_cgroupfs: bool = False            # this script switched Docker to the cgroupfs driver
    pulled_images: list[str] = field(default_factory=list)  # every tag and digest ever pulled
    personas: list[str] = field(default_factory=list)       # persona models built on this host
    images: dict[str, str] = field(default_factory=dict)    # default tag -> tag in use after an update
    rollback: dict = field(default_factory=dict)            # images, digests and backup before the last update

    @classmethod
    def load(cls) -> "State":
        if STATE_FILE.exists():
            known = cls.__dataclass_fields__
            return cls(**{k: v for k, v in json.loads(STATE_FILE.read_text()).items() if k in known})
        return cls()

    def save(self, r: "Runner") -> None:
        r.write(STATE_FILE, json.dumps(asdict(self), indent=2) + "\n")


# ---------------------------------------------------------------- command runner
class Runner:
    def __init__(self, dry_run: bool) -> None:
        self.dry_run = dry_run

    def run(self, cmd: list[str] | str, *, sudo: bool = False, readonly: bool = False,
            check: bool = True, capture: bool = False, timeout: int | None = None,
            shell: bool = False) -> subprocess.CompletedProcess:
        if sudo:
            cmd = ["sudo", "bash", "-c", cmd] if shell else ["sudo", *cmd]
            shell = False
        shown = cmd if isinstance(cmd, str) else " ".join(cmd)
        if self.dry_run and not readonly:
            log.info("[dry-run] %s", shown)
            return subprocess.CompletedProcess(cmd, 0, "", "")
        log.debug("$ %s", shown)
        return subprocess.run(cmd, shell=shell, check=check, text=True, timeout=timeout,
                              capture_output=capture)

    def out(self, cmd: list[str], timeout: int = 30) -> str | None:
        """Read-only command. Returns stdout, or None if it fails or is missing."""
        if not shutil.which(cmd[0]):
            return None
        try:
            return self.run(cmd, readonly=True, capture=True, timeout=timeout).stdout.strip()
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
            return None

    def write(self, path: Path, text: str, mode: int | None = None) -> None:
        if self.dry_run:
            log.info("[dry-run] write %s (%d bytes)", path, len(text))
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        if mode is not None:
            path.chmod(mode)

    def mkdir(self, path: Path) -> None:
        if self.dry_run:
            log.info("[dry-run] mkdir -p %s", path)
        else:
            path.mkdir(parents=True, exist_ok=True)


def secret(env_var: str, prompt: str) -> str:
    """Read a secret from the environment or the terminal, never from argv."""
    value = os.environ.get(env_var)
    if value:
        return value
    try:
        return getpass.getpass(prompt)
    except (EOFError, OSError):
        raise SystemExit(f"No terminal to prompt on. Set {env_var} in the environment instead.")


# ---------------------------------------------------------------- HTTP helpers
def http_json(url: str, payload: dict | None = None, timeout: int = 30,
              headers: dict[str, str] | None = None, method: str | None = None) -> dict | list:
    data = json.dumps(payload).encode() if payload is not None else None
    hdrs = {"Content-Type": "application/json", "Accept": "application/json", **(headers or {})}
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = resp.read()
        return json.loads(body) if body else {}


def reachable(url: str, timeout: int = 5) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            return resp.status < 500
    except (urllib.error.URLError, ConnectionError, TimeoutError, OSError):
        return False


def wait_http(url: str, name: str, timeout: int = 180, interval: int = 3) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if reachable(url):
            log.info("%s is up (%s)", name, url)
            return True
        time.sleep(interval)
    log.error("%s did not answer at %s within %ds", name, url, timeout)
    return False


# ---------------------------------------------------------------- facts and preflight
@dataclass
class Facts:
    os_release: str = "unknown"
    gpu: str | None = None
    vram_mib: int = 0
    driver: str | None = None
    ram_gib: float = 0.0
    disk_free_gib: float = 0.0
    encrypted: bool = False
    docker: str | None = None
    compose: str | None = None
    in_docker_group: bool = False
    toolkit: str | None = None
    ts_ip: str | None = None
    ts_dns: str | None = None
    nvidia_hw: bool = False               # an NVIDIA device is on the PCI bus
    gpu_issue: str | None = None          # mismatch | no-driver | failed
    gpu_error: str = ""                   # first line nvidia-smi printed on failure
    loaded_driver: str | None = None      # kernel module running now
    disk_driver: str | None = None        # kernel module modprobe would load
    docker_pkg: str | None = None         # docker.io, docker-ce, snap, ...
    docker_cli: bool = False              # the docker command exists
    docker_issue: str | None = None       # missing | stopped | permission
    docker_group_db: bool = False         # listed in /etc/group, even if this session predates it
    ts_state: str | None = None           # tailscale BackendState, None if tailscale is missing

    @property
    def ctx(self) -> int:
        return 16384 if self.vram_mib <= 8 * 1024 + 512 else 32768


def gpu_facts(r: Runner, f: Facts) -> None:
    """Fill the GPU fields and classify why nvidia-smi fails, if it does."""
    f.nvidia_hw = bool(r.out(["lspci", "-d", "10de:"]))
    try:
        m = re.search(r"Kernel Module\s+(?:for \S+\s+)?([\d.]+)", NVIDIA_PROC.read_text())
        f.loaded_driver = m.group(1) if m else None
    except OSError:
        f.loaded_driver = None
    f.disk_driver = r.out(["modinfo", "-F", "version", "nvidia"])
    if not shutil.which("nvidia-smi"):
        f.gpu_issue = "no-driver" if f.nvidia_hw else None
        return
    res = r.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
                 "--format=csv,noheader,nounits"], readonly=True, capture=True, check=False, timeout=30)
    if res.returncode == 0 and res.stdout.strip():
        name, mem, drv = [x.strip() for x in res.stdout.splitlines()[0].split(",")]
        f.gpu, f.vram_mib, f.driver = name, int(float(mem)), drv
        return
    text = f"{res.stdout}\n{res.stderr}".strip()
    f.gpu_error = text.splitlines()[0] if text else f"exit {res.returncode}"
    stale = bool(f.loaded_driver and f.disk_driver and f.loaded_driver != f.disk_driver)
    if "version mismatch" in text.lower() or stale:
        f.gpu_issue = "mismatch"
    elif f.loaded_driver is None and f.disk_driver is None:
        f.gpu_issue = "no-driver"
    else:
        f.gpu_issue = "failed"


def docker_facts(r: Runner, f: Facts) -> None:
    """Find out whether Docker is installed, running and usable by this user, and why not."""
    user = os.environ.get("USER") or getpass.getuser()
    f.in_docker_group = "docker" in (r.out(["id", "-nG"]) or "").split()
    entry = r.out(["getent", "group", "docker"]) or ""
    f.docker_group_db = user in entry.rpartition(":")[2].split(",")
    f.docker_cli = bool(shutil.which("docker"))
    f.docker = f.compose = None
    f.docker_issue = None
    if not f.docker_cli:
        f.docker_issue = "missing"
        return
    f.docker = r.out(["docker", "version", "--format", "{{.Server.Version}}"])
    f.compose = r.out(["docker", "compose", "version", "--short"])
    f.docker_pkg = docker_package(r)
    if not f.docker:
        res = r.run(["docker", "info"], readonly=True, capture=True, check=False, timeout=30)
        text = f"{res.stdout}\n{res.stderr}".lower()
        f.docker_issue = "permission" if "permission denied" in text else "stopped"


def docker_package(r: Runner) -> str | None:
    """Name the package that provides the docker binary, or 'snap'."""
    path = shutil.which("docker")
    if not path:
        return None
    real = os.path.realpath(path)
    if real.startswith("/snap/"):
        return "snap"
    owner = r.out(["dpkg", "-S", real]) or r.out(["dpkg", "-S", path]) or ""
    return owner.split(":")[0].strip() or None


def gather(r: Runner) -> Facts:
    f = Facts()
    osr = Path("/etc/os-release")
    if osr.exists():
        m = re.search(r'^PRETTY_NAME="?([^"\n]+)', osr.read_text(), re.M)
        f.os_release = m.group(1) if m else "unknown"
    gpu_facts(r, f)
    m = re.search(r"^MemTotal:\s+(\d+) kB", Path("/proc/meminfo").read_text(), re.M)
    f.ram_gib = int(m.group(1)) / 1024 / 1024 if m else 0.0
    f.disk_free_gib = shutil.disk_usage(Path.home()).free / 1024 ** 3
    f.encrypted = "crypt" in (r.out(["lsblk", "-o", "TYPE", "-n"]) or "").split()
    docker_facts(r, f)
    f.toolkit = r.out(["nvidia-ctk", "--version"])
    ts = r.out(["tailscale", "status", "--json"]) if shutil.which("tailscale") else None
    if shutil.which("tailscale") and not ts:
        f.ts_state = "Unknown"
    if ts:
        try:
            status = json.loads(ts)
            f.ts_state = status.get("BackendState")
            self_node = status.get("Self") or {}
            f.ts_dns = (self_node.get("DNSName") or "").rstrip(".") or None
            f.ts_ip = next((ip for ip in self_node.get("TailscaleIPs", []) if ":" not in ip), None)
        except json.JSONDecodeError:
            pass
    return f


def report(f: Facts) -> list[str]:
    """Print the preflight table and return blocking problems."""
    ok, warn, bad, fix = "ok  ", "WARN", "FAIL", "FIX "
    rows: list[tuple[str, str, str]] = []
    problems: list[str] = []

    def row(good: bool, name: str, detail: str, problem: str | None = None, soft: bool = False) -> None:
        rows.append((ok if good else (warn if soft else bad), name, detail))
        if not good and problem and not soft:
            problems.append(problem)

    row("22.04" in f.os_release or "24.04" in f.os_release, "OS", f.os_release, soft=True)
    if f.gpu:
        row(True, "GPU", f"{f.gpu}, {f.vram_mib} MiB, driver {f.driver}")
    elif f.gpu_issue == "mismatch":
        rows.append((fix, "GPU", f"driver loaded {f.loaded_driver or '?'}, installed "
                     f"{f.disk_driver or '?'}. install rebuilds the boot image, then needs a reboot"))
    elif f.gpu_issue == "no-driver" and f.nvidia_hw:
        rows.append((fix, "GPU", "NVIDIA card found, no driver. install runs ubuntu-drivers, then needs a reboot"))
    else:
        row(False, "GPU", f.gpu_error or "no NVIDIA GPU found",
            "nvidia-smi fails for a reason install cannot repair. Run it by hand and fix the error it prints.")
    row(f.ram_gib >= MIN_RAM_GIB, "RAM", f"{f.ram_gib:.1f} GiB" + ("" if f.ram_gib >= MOE_MIN_RAM_GIB
        else f", 35B-A3B needs {MOE_MIN_RAM_GIB} GiB"), "The stack needs at least 16 GB of RAM.")
    row(bool(f.toolkit), "Container Toolkit", f.toolkit or "missing, install will add it", soft=True)
    row(f.disk_free_gib >= MIN_DISK_GIB, "Disk free", f"{f.disk_free_gib:.0f} GiB (need {MIN_DISK_GIB})",
        f"Free at least {MIN_DISK_GIB} GiB in your home volume.")
    row(f.encrypted, "Disk encryption", "LUKS volume present" if f.encrypted else "no crypt device found",
        soft=True)
    if f.docker:
        row(True, "Docker", f.docker)
    else:
        rows.append((fix, "Docker", {"missing": "not installed. install adds Ubuntu's docker.io",
                                     "stopped": "installed but the service is not running. install starts it",
                                     "permission": "running but this session cannot use it. install fixes access"}
                     .get(f.docker_issue or "", "not usable. install repairs it")))
    if not f.docker_cli:
        rows.append((fix, "Compose plugin", "added with Docker (docker-compose-v2)"))
    elif f.docker and not f.compose and f.docker_pkg in COMPOSE_PACKAGE:
        rows.append((fix, "Compose plugin", f"missing. install adds {COMPOSE_PACKAGE[f.docker_pkg]} "
                     f"(Docker came from {f.docker_pkg})"))
    else:
        row(bool(f.compose) or not f.docker, "Compose plugin", f.compose or "missing",
            f"Install Docker Compose v2 for your Docker ({f.docker_pkg or 'unknown source'}). "
            "See https://docs.docker.com/compose/install/linux/")
    if f.in_docker_group:
        row(True, "docker group", "member")
    else:
        rows.append((fix, "docker group", "member, not yet in this session. install continues under the group"
                     if f.docker_group_db else "not a member. install adds you"))
    if f.ts_ip:
        row(True, "Tailscale", f"{f.ts_dns} ({f.ts_ip})")
    else:
        rows.append((fix, "Tailscale", "not installed. install adds it and starts the login" if f.ts_state is None
                     else f"{f.ts_state or 'not connected'}. install runs tailscale up (approve the login URL)"))
    print()
    for status, name, detail in rows:
        print(f"{status}  {name:<18} {detail}")
    print()
    return problems


# ---------------------------------------------------------------- automatic repairs
def fix_compose(r: Runner, f: Facts) -> None:
    pkg = COMPOSE_PACKAGE[f.docker_pkg or ""]
    log.info("Docker came from %s, installing %s for docker compose", f.docker_pkg, pkg)
    r.run(["apt-get", "update"], sudo=True, check=False)
    res = r.run(["apt-get", "install", "-y", pkg], sudo=True, check=False)
    if res.returncode:
        log.error("apt could not install %s. Install Docker Compose v2 by hand, then re-run.", pkg)


def fix_driver(r: Runner, f: Facts) -> None:
    """Repair a driver that will only work after a reboot. The caller asks for the reboot."""
    kver = os.uname().release
    if f.gpu_issue == "no-driver":
        log.info("No NVIDIA driver is installed. Installing the recommended one with ubuntu-drivers")
        if not shutil.which("ubuntu-drivers"):
            r.run(["apt-get", "install", "-y", "ubuntu-drivers-common"], sudo=True)
        r.run(["ubuntu-drivers", "install"], sudo=True)
        return
    log.info("NVIDIA kernel module %s is loaded but %s is installed. The package was updated "
             "after the last boot.", f.loaded_driver or "?", f.disk_driver or "?")
    if shutil.which("dkms") and not r.out(["modinfo", "-k", kver, "-F", "version", "nvidia"]):
        log.info("No nvidia module is built for kernel %s. Building it with DKMS", kver)
        r.run(["dkms", "autoinstall", "-k", kver], sudo=True)
    # The boot image (initramfs) carries its own copy of the module and loads it before the
    # disk is consulted. If it was not rebuilt after the update, every reboot brings the old
    # module back. Rebuilding it is safe and takes under a minute.
    log.info("Rebuilding the boot image for kernel %s so the next boot loads the new module", kver)
    r.run(["update-initramfs", "-u", "-k", kver], sudo=True)


def autofix(r: Runner, f: Facts, reboot: bool) -> tuple[Facts, int | None]:
    """Repair what install knows how to repair. Returns fresh facts, or an exit code to stop with."""
    changed = ensure_dependencies(r, f)
    if changed and not r.dry_run:
        f = gather(r)
    if f.docker and not f.compose and f.docker_pkg in COMPOSE_PACKAGE:
        fix_compose(r, f)
        changed = True
    if not f.gpu and f.gpu_issue in ("mismatch", "no-driver") and (f.nvidia_hw or f.gpu_issue == "mismatch"):
        fix_driver(r, f)
        if reboot:
            log.warning("Rebooting now. Run the same install command again once the host is back.")
            r.run(["systemctl", "reboot"], sudo=True)
        else:
            print("\nThe NVIDIA driver is repaired but only takes effect after a reboot.\n"
                  "  sudo reboot\n"
                  f"  then run the same command again ({Path(sys.argv[0]).name} install)\n"
                  "  or re-run with --reboot to reboot automatically\n")
        return f, 3
    if changed and not r.dry_run:
        f = gather(r)
    if not r.dry_run:
        if not f.docker:
            log.error("Docker is still not usable (%s). Check 'sudo systemctl status docker' and "
                      "'docker info', then run the same command again.", f.docker_issue or "unknown")
            return f, 1
        if not f.ts_ip:
            log.error("This host is not on the tailnet yet. Finish 'sudo tailscale up', then run the "
                      "same command again.")
            return f, 1
    return f, None


def apt_install(r: Runner, packages: list[str], updated: list[bool]) -> None:
    if not updated[0]:
        r.run(["apt-get", "update"], sudo=True, check=False)
        updated[0] = True
    r.run(["apt-get", "install", "-y", *packages], sudo=True)


def install_docker(r: Runner, updated: list[bool]) -> None:
    """Ubuntu's own Docker, with the matching docker-compose-v2 package."""
    log.info("Installing Docker from Ubuntu's docker.io and docker-compose-v2 packages")
    apt_install(r, ["docker.io", "docker-compose-v2"], updated)
    state = State.load()
    state.installed_docker = True
    r.mkdir(STACK)
    state.save(r)


def reexec_with_docker_group(r: Runner) -> None:
    """Continue this same command under the docker group, so no logout is needed."""
    if r.dry_run:
        log.info("[dry-run] re-run this command under 'sg docker'")
        return
    if os.environ.get("SECLM_SG"):
        raise SystemExit("Still no access to Docker after joining the docker group. Log out and back in, "
                         "then run the same command again.")
    log.info("Continuing under the docker group (no logout needed)")
    sys.stdout.flush()
    sys.stderr.flush()
    os.environ["SECLM_SG"] = "1"
    os.execvp("sg", ["sg", "docker", "-c", shlex.join([sys.executable, *sys.argv])])


def ensure_dependencies(r: Runner, f: Facts) -> bool:
    """Install or repair what the stack needs. Returns True if anything changed."""
    changed = False
    updated = [False]
    user = os.environ.get("USER") or getpass.getuser()
    tools = []
    if f.ts_state is None and not shutil.which("curl"):
        tools.append("curl")
    if not shutil.which("lspci"):
        tools.append("pciutils")
    if tools:
        log.info("Installing %s", ", ".join(tools))
        apt_install(r, tools, updated)
        changed = True
    if f.docker_issue == "stopped" and "docker.service" not in (
            r.out(["systemctl", "list-unit-files", "docker.service"]) or ""):
        log.info("The docker command is present but the Docker service is not installed")
        f.docker_issue = "missing"
    if f.docker_issue == "missing":
        install_docker(r, updated)
        changed = True
    if f.docker_issue in ("missing", "stopped"):
        log.info("Enabling and starting the Docker service")
        r.run(["systemctl", "enable", "--now", "docker"], sudo=True)
        changed = True
    if not f.docker_group_db:
        log.info("Adding %s to the docker group", user)
        r.run(["usermod", "-aG", "docker", user], sudo=True)
        changed = True
    if f.ts_state is None:
        log.info("Installing Tailscale from tailscale.com")
        r.run("curl -fsSL https://tailscale.com/install.sh | sh", sudo=True, shell=True)
        changed = True
    if not f.ts_ip:
        log.info("Connecting to the tailnet. Open the login URL tailscale prints if it asks.")
        if r.run(["tailscale", "up"], sudo=True, check=False).returncode:
            log.warning("tailscale up did not finish. Run 'sudo tailscale up' with the flags this host "
                        "normally uses, then run the same install command again.")
        changed = True
    if not f.in_docker_group:
        # Group changes only reach new sessions. Re-run this command inside one.
        reexec_with_docker_group(r)
    elif f.docker_issue == "permission":
        r.run(["systemctl", "restart", "docker"], sudo=True)
        changed = True
    return changed


def note_pull(r: Runner, state: State, ref: str) -> None:
    """Record an image this script is about to pull, unless the host already had it."""
    if ref in state.pulled_images:
        return
    if r.out(["docker", "image", "inspect", "--format", "{{.Id}}", ref]) is None:
        state.pulled_images.append(ref)


# ---------------------------------------------------------------- shared pieces
def gpu_block() -> list[str]:
    return ["    deploy:", "      resources:", "        reservations:", "          devices:",
            "            - driver: nvidia", "              count: all", "              capabilities: [gpu]"]


def tag_for(state: State, default: str) -> str:
    """The tag in use for an image: the default from this file, unless 'update' moved it on."""
    return state.images.get(default, default)


def img(state: State, default: str) -> str:
    tag = tag_for(state, default)
    return state.digests.get(tag, tag)


def compose(r: Runner, *args: str) -> None:
    r.run(["docker", "compose", "-p", PROJECT, "--project-directory", str(STACK),
           "-f", str(STACK / "docker-compose.yml"), *args])


def env_file() -> dict[str, str]:
    path = STACK / ".env"
    env: dict[str, str] = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if "=" in line and not line.startswith("#"):
                k, v = line.split("=", 1)
                env[k] = v
    return env


def ensure_env(r: Runner, wanted: dict[str, str]) -> None:
    """Add keys that are missing. Never rotates an existing secret."""
    env = env_file()
    added = {k: v for k, v in wanted.items() if k not in env}
    if added or not (STACK / ".env").exists():
        env.update(added)
        r.write(STACK / ".env", "".join(f"{k}={v}\n" for k, v in env.items()), mode=0o600)


def pin_images(r: Runner, state: State, defaults: list[str], upgrade: bool) -> None:
    for tag in (tag_for(state, d) for d in defaults):
        if tag in state.digests and not upgrade:
            log.info("Pinned %s -> %s", tag, state.digests[tag])
            continue
        log.info("Pulling %s", tag)
        r.run(["docker", "pull", tag])
        if r.dry_run:
            continue
        raw = r.out(["docker", "image", "inspect", "--format", "{{json .RepoDigests}}", tag]) or "[]"
        digests = json.loads(raw)
        if not digests:
            raise SystemExit(f"No repo digest for {tag}; cannot pin it.")
        state.digests[tag] = digests[0]
        for ref in (tag, digests[0]):
            if ref not in state.pulled_images:
                state.pulled_images.append(ref)
        log.info("Pinned %s -> %s", tag, digests[0])


def pull_model(r: Runner, api: str, name: str) -> None:
    if r.dry_run:
        log.info("[dry-run] pull %s via %s", name, api)
        return
    log.info("Pulling model %s", name)
    req = urllib.request.Request(f"{api}/api/pull", data=json.dumps({"model": name}).encode(),
                                 headers={"Content-Type": "application/json"})
    last = -10
    with urllib.request.urlopen(req, timeout=3600) as resp:
        for raw in resp:
            msg = json.loads(raw)
            if "error" in msg:
                raise SystemExit(f"Pull of {name} failed: {msg['error']}")
            total, done = msg.get("total"), msg.get("completed")
            if total and done:
                pct = int(done * 100 / total)
                if pct >= last + 10:
                    log.info("  %s %d%%", name, pct)
                    last = pct
    log.info("Pulled %s", name)


def modelfile(base: str, system: str, temperature: float, ctx: int) -> str:
    return (f"FROM {base}\nPARAMETER num_ctx {ctx}\nPARAMETER temperature {temperature}\n"
            f'PARAMETER top_p 0.95\nSYSTEM """\n{system}\n"""\n')


@dataclass
class Persona:
    name: str
    system: str
    temperature: float
    source: str                           # "built-in" or the file name

    @property
    def tokens(self) -> int:
        return int(len(self.system) / 3.5)  # rough, errs high for English prose


BUILTIN_PERSONAS = (Persona("sec-dev", SEC_DEV_SYSTEM, 0.6, "built-in"),)


def parse_persona(path: Path) -> Persona:
    """Read a persona file: optional front matter (name, temperature), then the system prompt."""
    text = path.read_text(encoding="utf-8")
    meta: dict[str, str] = {}
    if text.startswith("---"):
        end = text.find("\n---", 3)
        if end == -1:
            raise SystemExit(f"{path}: the front matter has no closing --- line")
        for line in text[3:end].splitlines():
            key, sep, value = line.partition(":")
            if sep:
                meta[key.strip().lower()] = value.strip()
        text = text[end + 4:]
    name = meta.get("name") or path.stem
    if not re.fullmatch(r"[a-z0-9][a-z0-9._-]*", name):
        raise SystemExit(f"{path}: persona name {name!r} may use only lowercase letters, digits, '.', '_' and '-'")
    try:
        temperature = float(meta.get("temperature", "0.6"))
    except ValueError:
        raise SystemExit(f"{path}: temperature {meta['temperature']!r} is not a number") from None
    system = text.strip().replace('"""', "\'\'\'")   # a triple quote would end the Modelfile SYSTEM block
    if not system:
        raise SystemExit(f"{path}: the file has no instructions after the front matter")
    return Persona(name, system, temperature, path.name)


def load_personas(directory: Path | None = None) -> list[Persona]:
    """Built-in personas, then every *.md in the persona folder. A file replaces a built-in of the same name."""
    found = {p.name: p for p in BUILTIN_PERSONAS}
    folder = directory or PERSONA_DIR
    if folder.is_dir():
        for path in sorted(folder.glob("*.md")):
            if path.name.lower() == "readme.md":
                continue
            persona = parse_persona(path)
            if persona.name in found and found[persona.name].source != "built-in":
                raise SystemExit(f"{path}: persona {persona.name!r} is also defined in {found[persona.name].source}")
            found[persona.name] = persona
    return list(found.values())


def build_personas(r: Runner, state: State) -> list[str]:
    """Build every persona as an Ollama model and remove persona models whose file is gone."""
    if not PERSONA_DIR.is_dir():
        log.info("Creating %s. Built-in personas only until persona files are added.", PERSONA_DIR)
        r.mkdir(PERSONA_DIR)
    mf_dir = ROOT / "exports" / "modelfiles"
    built: list[str] = []
    for p in load_personas():
        if p.tokens > state.ctx // 2:
            log.warning("Persona %s is about %d tokens, more than half its %d-token context. "
                        "Long drafts may be cut off. Draft one section at a time.", p.name, p.tokens, state.ctx)
        r.write(mf_dir / f"{p.name}.Modelfile", modelfile(CHAT_MODEL, p.system, p.temperature, state.ctx))
        r.run(["docker", "exec", "ollama", "ollama", "create", p.name,
               "-f", f"/exports/modelfiles/{p.name}.Modelfile"])
        log.info("Persona %s built on %s from %s (context %d)", p.name, CHAT_MODEL, p.source, state.ctx)
        built.append(p.name)
    for gone in sorted(set(state.personas) - set(built)):
        r.run(["docker", "exec", "ollama", "ollama", "rm", gone], check=False)
        r.run(["rm", "-f", str(mf_dir / f"{gone}.Modelfile")], check=False)
        log.info("Removing persona %s, its file is no longer in %s", gone, PERSONA_DIR)
    state.personas = built
    state.save(r)
    return built


def personas_cmd(r: Runner, args: argparse.Namespace) -> int:
    found = load_personas()
    if args.list:
        print(f"Persona folder  {PERSONA_DIR}{'' if PERSONA_DIR.is_dir() else '  (not present)'}")
        for p in found:
            print(f"  {p.name:<24} {p.source:<28} temperature {p.temperature:<4} about {p.tokens} tokens")
        return 0
    state = require_stack()
    build_personas(r, state)
    return 0


def placement(api: str, model: str) -> tuple[int, int] | None:
    try:
        for m in http_json(f"{api}/api/ps").get("models", []):  # type: ignore[union-attr]
            if m.get("name", "").split(":")[0] == model.split(":")[0]:
                return int(m.get("size", 0)), int(m.get("size_vram", 0))
    except (urllib.error.URLError, ConnectionError, OSError):
        pass
    return None


def unload(api: str, model: str) -> None:
    try:
        http_json(f"{api}/api/generate", {"model": model, "keep_alive": 0}, timeout=60)
    except (urllib.error.URLError, OSError):
        pass


def tune_ctx(r: Runner, api: str) -> int:
    """Largest context in CTX_CANDIDATES at which the chat model still loads 100% on the GPU."""
    if r.dry_run:
        log.info("[dry-run] measure GPU placement at contexts %s", ", ".join(map(str, CTX_CANDIDATES)))
        return CTX_CANDIDATES[-2]
    log.info("Finding the largest context that fits in video memory. Each try loads the model once.")
    best = 0.0
    for n in CTX_CANDIDATES:
        unload(api, CHAT_MODEL)
        try:
            http_json(f"{api}/api/generate", {"model": CHAT_MODEL, "prompt": "OK", "stream": False,
                      "keep_alive": "2m", "options": {"num_ctx": n, "num_predict": 1}}, timeout=900)
        except (urllib.error.URLError, OSError) as exc:
            log.info("  context %6d  did not load (%s)", n, exc)
            continue
        placed = placement(api, CHAT_MODEL)
        pct = 100 * placed[1] / placed[0] if placed and placed[0] else 0
        log.info("  context %6d  %3.0f%% on GPU", n, pct)
        best = max(best, pct)
        if pct >= 99.5:
            unload(api, CHAT_MODEL)
            return n
    unload(api, CHAT_MODEL)
    if best == 0:
        raise SystemExit("The model loaded with nothing on the GPU at every size, so the GPU is not reaching "
                         "Ollama. Run './seclm_stack.py status --fix' and then this command again.")
    log.warning("Even %d tokens did not fit fully on the GPU. Using it anyway.", CTX_CANDIDATES[-1])
    return CTX_CANDIDATES[-1]


def retune(r: Runner, state: State, api: str, fixed: int | None = None) -> bool:
    """Measure the context again, and restart Ollama with it when it changed."""
    ensure_ollama_gpu(r)
    tuned = fixed or tune_ctx(r, api)
    if tuned == state.ctx:
        log.info("Context stays at %d tokens", tuned)
        return True
    log.info("Context length %d -> %d tokens", state.ctx, tuned)
    state.ctx = tuned
    state.save(r)
    r.write(STACK / "docker-compose.yml", render_stack(state))
    compose(r, "up", "-d")
    return r.dry_run or wait_http(f"{api}/api/version", "Ollama")


def smoke_test(r: Runner, api: str, model: str, want_gpu: bool) -> bool:
    if r.dry_run:
        log.info("[dry-run] smoke test %s", model)
        return True
    log.info("Smoke test on %s, first load can take a minute", model)
    out = http_json(f"{api}/api/generate", {"model": model, "prompt": "Reply with the single word OK.",
                    "stream": False, "options": {"num_predict": 8}}, timeout=900)
    log.info("Model replied: %r", (out.get("response") or "").strip()[:60])  # type: ignore[union-attr]
    if not want_gpu:
        return True
    placed = placement(api, model)
    if not placed:
        log.warning("Could not read model placement from /api/ps")
        return False
    size, vram = placed
    pct = 100 * vram / size if size else 0
    if pct >= 99.5:
        log.info("Placement %.0f%% GPU (%.1f GB). Good.", pct, size / 1e9)
        return True
    log.warning("Placement only %.0f%% GPU. Re-run install with a smaller --ctx.", pct)
    return False


# ---------------------------------------------------------------- tailscale
def serve_status(r: Runner) -> dict:
    raw = r.out(["sudo", "-n", "tailscale", "serve", "status", "--json"]) or \
        r.out(["tailscale", "serve", "status", "--json"]) or "{}"
    try:
        return json.loads(raw) or {}
    except json.JSONDecodeError:
        return {}


def ts_serve(r: Runner, args: list[str], port: int, what: str) -> bool:
    """Run `tailscale serve --bg ...` unless the port already has a handler."""
    existing = serve_status(r)
    if str(port) in (existing.get("TCP") or {}):
        log.info("tailscale serve already handles tailnet port %d, leaving it as is", port)
        return True
    log.info("Publishing %s on tailnet port %d", what, port)
    res = r.run(["tailscale", "serve", "--bg", *args], sudo=True, check=False, capture=True, timeout=60)
    if res.returncode == 0:
        return True
    log.warning("tailscale serve failed for %s. Serve needs HTTPS certificates enabled for the "
                "tailnet (admin console, DNS page). Output:\n%s%s", what, res.stdout, res.stderr)
    return False


def resolve_peer(r: Runner, host: str) -> str:
    try:
        return str(ipaddress.ip_address(host))
    except ValueError:
        pass
    ip = r.out(["tailscale", "ip", "-4", host])
    if not ip:
        raise SystemExit(f"Cannot resolve '{host}' on the tailnet. Use its MagicDNS name or 100.x address.")
    return ip.splitlines()[0].strip()


# ---------------------------------------------------------------- the stack
def require_stack() -> State:
    """Load the state of an installed stack, or stop with the next step to take."""
    state = State.load()
    if state.role in ("engine", "ui"):
        raise SystemExit(f"This host has the older two-host layout (role '{state.role}'). Run "
                         "'./seclm_stack.py uninstall', then './seclm_stack.py install'.")
    if state.role != "stack":
        raise SystemExit("The stack is not installed on this host yet. Run './seclm_stack.py install' first.")
    return state


def render_stack(state: State) -> str:
    """The compose file. Every published port binds to 127.0.0.1; the services reach each other by name."""
    cap = tool_cap(state.ctx)
    webui_env = [
        "      - WEBUI_SECRET_KEY=${WEBUI_SECRET_KEY}",
        f"      - ENABLE_SIGNUP={'true' if state.signup else 'false'}",
        # The GPU Ollama serves the chat model and the personas, the CPU Ollama the small models.
        "      - OLLAMA_BASE_URLS=http://ollama:11434;http://ollama-cpu:11434",
        "      - RAG_EMBEDDING_ENGINE=ollama",
        f"      - RAG_EMBEDDING_MODEL={EMBED_MODEL}",
        "      - RAG_OLLAMA_BASE_URL=http://ollama-cpu:11434",
        "      - ENABLE_RAG_HYBRID_SEARCH=true",
        "      - CHUNK_SIZE=1000", "      - CHUNK_OVERLAP=200", "      - RAG_TOP_K=6",
        f"      - ENABLE_OPENAI_API={'true' if state.moe else 'false'}",
        "      - ANONYMIZED_TELEMETRY=false", "      - DO_NOT_TRACK=true", "      - SCARF_NO_ANALYTICS=true",
        f"      - DEFAULT_MODELS={DEFAULT_PERSONA}:latest",
        # Versions are managed by 'seclm_stack.py update', not the in-app banner.
        "      - ENABLE_VERSION_UPDATE_CHECK=false",
        # Background jobs (titles, tags, follow-ups, search queries) run on the CPU Ollama.
        f"      - TASK_MODEL={TASK_MODEL}",
        # The script's settings and knowledge steps use an API key. Open WebUI 0.14 ships with keys off.
        "      - ENABLE_API_KEYS=true",
        # One file read, tool result or fetched page may use about 30% of the model's context.
        # Open WebUI's defaults (100,000 characters) are sized for large cloud models.
        f"      - TOOL_OUTPUT_MAX_CHARS={cap}", f"      - VIEW_FILE_MAX_CHARS={cap}",
        f"      - VIEW_FILE_DEFAULT_MAX_CHARS={min(10000, cap // 2)}",
        f"      - WEB_FETCH_MAX_CONTENT_LENGTH={cap}",
        # Web search through the local SearXNG, which queries Google, Bing and others.
        "      - ENABLE_WEB_SEARCH=true", "      - WEB_SEARCH_ENGINE=searxng",
        "      - SEARXNG_QUERY_URL=http://searxng:8080/search", "      - WEB_SEARCH_RESULT_COUNT=5"]
    if state.webui_url:
        webui_env.append(f"      - WEBUI_URL={state.webui_url}")
    if state.moe:
        webui_env += ["      - OPENAI_API_BASE_URL=http://llamacpp:8080/v1",
                      "      - OPENAI_API_KEY=${LLAMACPP_API_KEY}"]
    y = ["# Generated by seclm_stack.py. Edit setup.json and re-run, not this file.",
         f"name: {PROJECT}", "services:",
         "  ollama:", f"    image: {img(state, OLLAMA_IMAGE)}", "    container_name: ollama",
         "    restart: unless-stopped", "    environment:",
         "      - OLLAMA_FLASH_ATTENTION=1", "      - OLLAMA_KV_CACHE_TYPE=q8_0",
         f"      - OLLAMA_CONTEXT_LENGTH={state.ctx}",
         f"      - OLLAMA_KEEP_ALIVE={'5m' if state.moe else '30m'}",
         "      - OLLAMA_MAX_LOADED_MODELS=1",
         "    volumes:", "      - ollama:/root/.ollama", "      - ../exports:/exports:ro",
         "    ports:", f'      - "127.0.0.1:{GPU_OLLAMA_PORT}:11434"', *gpu_block(), "",
         # No GPU reservation, so the embedding and task models never take video memory from the chat model.
         "  ollama-cpu:", f"    image: {img(state, OLLAMA_IMAGE)}", "    container_name: ollama-cpu",
         "    restart: unless-stopped", "    environment:",
         # An invalid GPU id keeps this Ollama on the processor even where nvidia is Docker's default runtime.
         "      - CUDA_VISIBLE_DEVICES=-1",
         "      - OLLAMA_KEEP_ALIVE=30m", "      - OLLAMA_CONTEXT_LENGTH=8192",
         "    volumes:", "      - ollama-cpu:/root/.ollama",
         "    ports:", f'      - "127.0.0.1:{CPU_OLLAMA_PORT}:11434"', "",
         "  open-webui:", f"    image: {img(state, OPENWEBUI_IMAGE)}", "    container_name: open-webui",
         "    restart: unless-stopped", "    depends_on: [ollama, ollama-cpu, searxng]",
         "    ports:", f'      - "127.0.0.1:{UI_PORT}:8080"', "    environment:", *webui_env,
         "    volumes:", "      - open-webui:/app/backend/data", "",
         # No published port. Only Open WebUI reaches it, over the compose network.
         "  searxng:", f"    image: {img(state, SEARXNG_IMAGE)}", "    container_name: searxng",
         "    restart: unless-stopped",
         "    volumes:", "      - ./searxng/settings.yml:/etc/searxng/settings.yml:ro", ""]
    if state.moe:
        offload = ["--cpu-moe"] if state.n_cpu_moe is None else ["--n-cpu-moe", str(state.n_cpu_moe)]
        args = ["-hf", MOE_HF_MODEL, "--no-mmproj", "--alias", MOE_ALIAS, "--host", "0.0.0.0",
                "--port", "8080", "-ngl", "99", *offload, "-c", str(state.ctx),
                "--cache-type-k", "q8_0", "--cache-type-v", "q8_0", "--jinja",
                "--temp", "0.6", "--top-p", "0.95", "--api-key", "${LLAMACPP_API_KEY}"]
        y += ["  llamacpp:", f"    image: {img(state, LLAMACPP_IMAGE)}", "    container_name: llamacpp",
              "    restart: unless-stopped", f"    command: {json.dumps(args)}",
              "    environment:", "      - LLAMA_CACHE=/models",
              "    volumes:", "      - llamacpp-models:/models",
              "    ports:", f'      - "127.0.0.1:{MOE_PORT}:8080"', *gpu_block(), ""]
    y += ["volumes:", "  ollama:", "  ollama-cpu:", "  open-webui:"] + (["  llamacpp-models:"] if state.moe else [])
    return "\n".join(y) + "\n"


def stack_images(state: State) -> list[str]:
    return [OLLAMA_IMAGE, OPENWEBUI_IMAGE, SEARXNG_IMAGE] + ([LLAMACPP_IMAGE] if state.moe else [])


def install_toolkit(r: Runner) -> None:
    log.info("Installing NVIDIA Container Toolkit")
    r.run(f"curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | "
          f"gpg --dearmor --yes -o {NVIDIA_KEYRING}", sudo=True, shell=True)
    r.run("curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/"
          "nvidia-container-toolkit.list | sed 's#deb https://#deb "
          f"[signed-by={NVIDIA_KEYRING}] https://#g' > {NVIDIA_LIST}", sudo=True, shell=True)
    r.run(["apt-get", "update"], sudo=True)
    r.run(["apt-get", "install", "-y", "nvidia-container-toolkit"], sudo=True)
    r.run(["nvidia-ctk", "runtime", "configure", "--runtime=docker"], sudo=True)
    r.run(["systemctl", "restart", "docker"], sudo=True)


def verify_gpu_in_docker(r: Runner) -> None:
    log.info("Checking GPU access from inside a container")
    res = r.run(["docker", "run", "--rm", "--gpus", "all", GPU_TEST_IMAGE, "nvidia-smi", "-L"],
                capture=True, check=False)
    if res.returncode != 0:
        raise SystemExit(f"GPU is not visible inside containers.\n{res.stderr}")
    if not r.dry_run:
        log.info("Container sees: %s", res.stdout.strip())


CGROUPFS = "native.cgroupdriver=cgroupfs"


def write_daemon_json(r: Runner, cfg: dict) -> None:
    """Replace /etc/docker/daemon.json, keeping a copy of the old one beside it."""
    if DAEMON_JSON.exists():
        r.run(["cp", "-p", str(DAEMON_JSON), f"{DAEMON_JSON}.seclm-bak"], sudo=True)
    if r.dry_run:
        log.info("[dry-run] write %s: %s", DAEMON_JSON, json.dumps(cfg))
        return
    subprocess.run(["sudo", "tee", str(DAEMON_JSON)], input=json.dumps(cfg, indent=2) + "\n",
                   text=True, check=True, stdout=subprocess.DEVNULL)


def ensure_cgroupfs(r: Runner, state: State) -> bool:
    """Run containers under Docker's cgroupfs driver. Returns True when Docker was restarted.

    Under the systemd driver, any 'systemctl daemon-reload' (package installs and unattended
    upgrades run one) rewrites the device rules of running containers and drops the GPU. Ollama
    then fails NVML with 'Unknown Error' and quietly runs the model on the processor. NVIDIA's
    documented workaround for Docker is the cgroupfs driver."""
    cfg = read_daemon_json(r)
    if cfg is None and DAEMON_JSON.exists():
        log.warning("Cannot read %s, so Docker stays on its current cgroup driver. Containers can lose the GPU "
                    "after 'systemctl daemon-reload'.", DAEMON_JSON)
        return False
    cfg = cfg or {}
    opts = [o for o in cfg.get("exec-opts", []) if isinstance(o, str)]
    if CGROUPFS in opts:
        if not state.set_cgroupfs and not r.dry_run:
            log.debug("Docker already uses the cgroupfs driver")
        return False
    log.info("Switching Docker to the cgroupfs driver so containers keep the GPU after a systemd reload "
             "(old file kept at %s.seclm-bak)", DAEMON_JSON)
    cfg["exec-opts"] = [o for o in opts if not o.startswith("native.cgroupdriver=")] + [CGROUPFS]
    write_daemon_json(r, cfg)
    r.run(["systemctl", "restart", "docker"], sudo=True)
    state.set_cgroupfs = True
    state.save(r)
    return True


def ollama_sees_gpu(r: Runner) -> tuple[bool, str]:
    """Ask NVML inside the running Ollama container. A container can lose the GPU while the host keeps it."""
    if not shutil.which("docker"):
        return False, "docker not found"
    res = r.run(["docker", "exec", "ollama", "nvidia-smi", "-L"], capture=True, check=False, readonly=True,
                timeout=60)
    text = ((res.stdout or "") + (res.stderr or "")).strip()
    return res.returncode == 0 and "GPU" in text, text.splitlines()[0] if text else "no output"


def ensure_ollama_gpu(r: Runner) -> None:
    """Recreate the Ollama container once if it has lost the GPU, and stop if that does not help."""
    if r.dry_run:
        log.info("[dry-run] check the GPU inside the ollama container")
        return
    ok, detail = ollama_sees_gpu(r)
    if ok:
        return
    log.warning("The ollama container cannot see the GPU (%s). Recreating it.", detail)
    compose(r, "up", "-d", "--force-recreate", "ollama")
    wait_http(f"http://127.0.0.1:{GPU_OLLAMA_PORT}/api/version", "Ollama")
    ok, detail = ollama_sees_gpu(r)
    if not ok:
        raise SystemExit(f"The ollama container still cannot see the GPU ({detail}). "
                         "Run 'nvidia-smi' on the host and fix what it reports, then re-run.")
    log.info("The ollama container sees the GPU again.")


def tool_cap(ctx: int) -> int:
    """Characters one tool result may return: about 30% of the context, at roughly 3.5 characters a token."""
    return max(8000, min(100_000, int(ctx * 0.30 * 3.5) // 1000 * 1000))


def render_searxng(secret_key: str) -> str:
    """SearXNG settings: our engine list, JSON output for Open WebUI, no public-instance limiter."""
    keep = "\n".join(f"      - {e}" for e in SEARCH_ENGINES)
    enable = "\n".join(f"  - name: {e}\n    disabled: false" for e in SEARCH_ENGINES)
    return f"""# Generated by seclm_stack.py. Private instance, reached only by Open WebUI.
use_default_settings:
  engines:
    keep_only:
{keep}
server:
  secret_key: "{secret_key}"
  limiter: false
  public_instance: false
  image_proxy: false
search:
  safe_search: 0
  formats:
    - html
    - json
engines:
{enable}
"""


def container_can_reach(r: Runner, container: str, url: str) -> bool:
    if r.dry_run:
        return True
    code = f"import urllib.request;urllib.request.urlopen('{url}',timeout=8)"
    res = r.run(["docker", "exec", container, "python3", "-c", code], check=False, capture=True)
    return res.returncode == 0




def pull_cpu_models(r: Runner) -> None:
    cpu_api = f"http://127.0.0.1:{CPU_OLLAMA_PORT}"
    pull_model(r, cpu_api, EMBED_MODEL)
    pull_model(r, cpu_api, TASK_MODEL)


def install(r: Runner, args: argparse.Namespace) -> int:
    state = State.load()
    if state.role in ("engine", "ui"):
        raise SystemExit(f"This host has the older two-host layout (role '{state.role}'). Run "
                         "'./seclm_stack.py uninstall' first, then install again.")
    facts = gather(r)
    facts, stop = autofix(r, facts, args.reboot)
    if stop is not None:
        return stop
    problems = report(facts)
    if problems:
        for p in problems:
            log.error(p)
        return 1
    state = State.load()   # autofix may have recorded a Docker install
    state.role = "stack"
    state.ctx = args.ctx or (state.ctx if STATE_FILE.exists() else facts.ctx)
    if not facts.toolkit:
        install_toolkit(r)
        state.installed_toolkit = True
    ensure_cgroupfs(r, state)
    note_pull(r, state, GPU_TEST_IMAGE)
    verify_gpu_in_docker(r)
    for sub in ("stack", "exports/modelfiles", "data/raw", "data/jsonl", "train", "eval", "backups"):
        r.mkdir(ROOT / sub)
    sx_key = env_file().get("SEARXNG_SECRET") or secrets.token_hex(32)
    ensure_env(r, {"WEBUI_SECRET_KEY": secrets.token_hex(32), "SEARXNG_SECRET": sx_key,
                   "LLAMACPP_API_KEY": "sk-" + secrets.token_hex(24)})
    if facts.ts_dns and not args.no_serve:
        state.webui_url = f"https://{facts.ts_dns}"
    r.write(STACK / "searxng" / "settings.yml", render_searxng(sx_key), mode=0o644)
    pin_images(r, state, stack_images(state), args.upgrade)
    state.save(r)
    r.write(STACK / "docker-compose.yml", render_stack(state))
    compose(r, "up", "-d")
    api = f"http://127.0.0.1:{GPU_OLLAMA_PORT}"
    if not r.dry_run and not (wait_http(f"{api}/api/version", "Ollama (GPU)")
                              and wait_http(f"http://127.0.0.1:{CPU_OLLAMA_PORT}/api/version", "Ollama (CPU)")):
        return 1
    if not args.skip_models:
        pull_model(r, api, CHAT_MODEL)
        if not retune(r, state, api, args.ctx):
            return 1
        build_personas(r, state)
        smoke_test(r, api, DEFAULT_PERSONA, want_gpu=True)
        pull_cpu_models(r)
    if not r.dry_run and not wait_http(f"http://127.0.0.1:{UI_PORT}/health", "Open WebUI", timeout=600):
        return 1
    if container_can_reach(r, "open-webui", "http://ollama:11434/api/version"):
        log.info("Open WebUI reaches the GPU Ollama")
    else:
        log.warning("Open WebUI cannot reach the GPU Ollama yet. Check 'docker logs ollama'.")
    if container_can_reach(r, "open-webui", "http://searxng:8080/healthz"):
        log.info("Web search ready through SearXNG (%s)", ", ".join(SEARCH_ENGINES))
    else:
        log.warning("Open WebUI cannot reach SearXNG yet. Check 'docker logs searxng'.")
    if not args.skip_frameworks:
        fetch_frameworks(r)
    served = (not args.no_serve) and ts_serve(r, [str(UI_PORT)], 443, "Open WebUI")
    print(f"""
Stack ready.
  Browser   {state.webui_url if served else f'http://127.0.0.1:{UI_PORT} (tailscale serve not active)'}
  Model     {CHAT_MODEL} on the GPU, context {state.ctx} tokens
Next
  1. Register in the browser. The first account becomes the administrator.
  2. Click your name (bottom left) > Settings > Authentication. Turn API Keys on, Save, confirm.
     Settings > Profile > API keys > Show > Create new secret key, then the copy icon.
  3. ./seclm_stack.py configure   (paste the key; closes sign-up and applies the settings)
Optional
  Licensed standards (EN 50600, ISO/IEC 27001, PCI DSS) in {LICENSED_DIR}, then
  ./seclm_stack.py knowledge  loads them with the public frameworks.
  ./seclm_stack.py acl  prints a tailnet policy that limits who reaches the interface.
""")
    return 0


def moe(r: Runner, args: argparse.Namespace) -> int:
    facts = gather(r)
    if facts.ram_gib < MOE_MIN_RAM_GIB and not args.force:
        log.error("This host reports %.1f GiB RAM. The 35B-A3B profile needs %d GiB. "
                  "Use --force to try anyway.", facts.ram_gib, MOE_MIN_RAM_GIB)
        return 1
    state = require_stack()
    state.moe = True
    state.n_cpu_moe = args.n_cpu_moe
    ensure_env(r, {"LLAMACPP_API_KEY": "sk-" + secrets.token_hex(24)})
    pin_images(r, state, [LLAMACPP_IMAGE], args.upgrade)
    state.save(r)
    r.write(STACK / "docker-compose.yml", render_stack(state))
    compose(r, "up", "-d")
    log.info("llama.cpp downloads %s (about 21 GB) on first start. Watch it with: docker logs -f llamacpp",
             MOE_HF_MODEL)
    if not r.dry_run:
        wait_http(f"http://127.0.0.1:{MOE_PORT}/health", "llama.cpp", timeout=args.wait, interval=15)
    print(f"""
Open WebUI keeps the connection settings it saved at first start, so the new
environment variables may be ignored. If '{MOE_ALIAS}' does not appear in the
model picker, add it in Settings > Connections > OpenAI API.
  URL  http://llamacpp:8080/v1
  Key  LLAMACPP_API_KEY in {STACK / '.env'}
Then create Workspace models on '{MOE_ALIAS}' with the system prompts in
{ROOT / 'exports' / 'modelfiles'}.
Tuning. Lower N with 'moe --n-cpu-moe N' until nvidia-smi shows about
7 GB used. That keeps more experts on the GPU and raises tokens per second.
""")
    return 0


def status(r: Runner, args: argparse.Namespace) -> int:
    state = require_stack()
    api = f"http://127.0.0.1:{GPU_OLLAMA_PORT}"
    rc = 0
    gf = Facts()
    gpu_facts(r, gf)
    if gf.gpu:
        print(f"ok    {'GPU':<14} {gf.gpu}, driver {gf.driver}")
    else:
        rc = 1
        print(f"FAIL  {'GPU':<14} {gf.gpu_error or 'no driver'}"
              + ("  (run 'install' to repair, then reboot)" if gf.gpu_issue == "mismatch" else ""))
    checks = [("Ollama (GPU)", f"{api}/api/version"),
              ("Ollama (CPU)", f"http://127.0.0.1:{CPU_OLLAMA_PORT}/api/version"),
              ("Open WebUI", f"http://127.0.0.1:{UI_PORT}/health")]
    if state.moe:
        checks.append(("llama.cpp", f"http://127.0.0.1:{MOE_PORT}/health"))
    for name, url in checks:
        up = reachable(url)
        rc |= 0 if up else 1
        print(f"{'ok  ' if up else 'DOWN'}  {name:<14} {url}")
    if reachable(f"{api}/api/version") and gf.gpu:
        sees, detail = ollama_sees_gpu(r)
        if not sees and getattr(args, "fix", False):
            ensure_ollama_gpu(r)
            sees, detail = ollama_sees_gpu(r)
        rc |= 0 if sees else 1
        print(f"{'ok  ' if sees else 'FAIL'}  {'GPU in Ollama':<14} "
              + (detail if sees else f"{detail}  (run 'status --fix' to recreate the container)"))
    try:
        for m in http_json(f"{api}/api/ps").get("models", []):  # type: ignore[union-attr]
            size, vram = int(m.get("size", 0)), int(m.get("size_vram", 0))
            pct = 100 * vram / size if size else 0
            whole = pct >= 99.5
            rc |= 0 if whole else 1
            print(f"{'ok  ' if whole else 'FAIL'}  {'loaded':<14} {m.get('name')}  {pct:.0f}% GPU"
                  + ("" if whole else "  (part runs on the processor, replies slow to a crawl)"))
    except (urllib.error.URLError, ConnectionError, OSError):
        pass
    web = serve_status(r).get("Web") or {}
    print(f"{'ok  ' if any(k.endswith(':443') for k in web) else 'MISS'}  tailscale serve 443 -> "
          f"{state.webui_url or 'n/a'}")
    print(f"      ctx={state.ctx} signup={'on' if state.signup else 'off'} moe={state.moe} "
          f"cgroup driver={'cgroupfs' if state.set_cgroupfs else 'not set by seclm'}")
    return rc


def lock_signup(r: Runner, _args: argparse.Namespace) -> int:
    state = require_stack()
    if r.dry_run:
        log.info("[dry-run] close sign-up through the Open WebUI admin API")
        return 0
    # Open WebUI keeps ENABLE_SIGNUP in its database after the first start, so this goes through the API.
    admin_config(check_key(r, api_key() or ""), ENABLE_SIGNUP=False)
    state.signup = False
    state.save(r)
    log.info("Sign-up closed. Only existing accounts can log in. 'configure' and 'knowledge' also do this.")
    return 0


def multipart(path: Path) -> tuple[bytes, str]:
    boundary = uuid.uuid4().hex
    ctype = "text/markdown" if path.suffix == ".md" else (mimetypes.guess_type(path.name)[0] or "application/octet-stream")
    head = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{path.name}\"\r\n"
            f"Content-Type: {ctype}\r\n\r\n").encode()
    return head + path.read_bytes() + f"\r\n--{boundary}--\r\n".encode(), f"multipart/form-data; boundary={boundary}"


def knowledge_files() -> list[Path]:
    """Everything that belongs in the Frameworks knowledge base, in a stable order."""
    files = sorted(NIST_DIR.glob("*.md")) + sorted(CSF_DIR.glob("*.md")) + sorted(UFC_DIR.glob("*.pdf"))
    if LICENSED_DIR.is_dir():
        files += sorted(f for f in LICENSED_DIR.rglob("*")
                        if f.is_file() and f.suffix.lower() in UPLOAD_TYPES and f.name != "README.txt")
    return files


def upload_key(path: Path) -> str:
    return f"{path.parent.name}/{path.name}"


WEBUI = f"http://127.0.0.1:{UI_PORT}/api/v1"


def api_key(interactive: bool = True) -> str | None:
    """The Open WebUI API key: environment, then ~/seclm/stack/.env, then a prompt."""
    key = os.environ.get("OPENWEBUI_API_KEY") or env_file().get("OPENWEBUI_API_KEY")
    if key or not interactive:
        return key
    print("An Open WebUI API key is needed once. In the browser click your name (bottom left) > Settings.\n"
          "  1. Authentication: turn API Keys on, Save, then Save again in the confirmation.\n"
          "  2. Profile > API keys: Show, Create new secret key, then the copy icon.\n"
          "Paste it here. It is kept in ~/seclm/stack/.env (mode 600).")
    return secret("OPENWEBUI_API_KEY", "Open WebUI API key: ")


def check_key(r: Runner, key: str) -> dict[str, str]:
    """Confirm the key works, then keep it in the .env file (mode 600) so later runs need no prompt."""
    if not key.strip():
        raise SystemExit("No API key was entered, so nothing was changed. Create one in the browser "
                         "(Settings > Profile > API keys) and run this command again on its own. "
                         "Piping its output, for example into tail, hides the prompt.")
    auth = {"Authorization": f"Bearer {key.strip()}"}
    try:
        http_json(f"{WEBUI}/knowledge/", headers=auth)
    except urllib.error.HTTPError as exc:
        raise SystemExit(f"Open WebUI refused the API key ({exc.code}). Either API Keys is off under Settings > "
                         "Authentication, or the key was deleted. Turn it on, create a new key under Settings > "
                         "Profile > API keys, and run this command again.")
    key = key.strip()
    if env_file().get("OPENWEBUI_API_KEY") != key:
        env = env_file()
        env["OPENWEBUI_API_KEY"] = key
        r.write(STACK / ".env", "".join(f"{k}={v}\n" for k, v in env.items()), mode=0o600)
    return auth


def admin_config(auth: dict[str, str], **changes: object) -> None:
    """Change Open WebUI's admin settings. The form takes every field back, so read it, change it and send it.
    The MFA fields are left out: Open WebUI changes those only from a signed-in browser session and
    refuses the whole request when an API key sends them, even unchanged."""
    cfg = dict(http_json(f"{WEBUI}/auths/admin/config", headers=auth))  # type: ignore[arg-type]
    cfg = {k: v for k, v in cfg.items() if k != "ENABLE_MFA" and not k.startswith("MFA_")}
    cfg.update(changes)
    http_json(f"{WEBUI}/auths/admin/config", cfg, headers=auth)


def upsert_model(auth: dict[str, str], mid: str, name: str, *, knowledge: dict | None = None,
                 active: bool | None = None) -> None:
    """Create or update Open WebUI's settings entry for a model, keeping what is already there."""
    try:
        model = http_json(f"{WEBUI}/models/model?id={urllib.parse.quote(mid)}", headers=auth)
    except urllib.error.HTTPError as exc:
        if exc.code not in (401, 404):
            raise
        model = None
    meta = dict((model or {}).get("meta") or {})  # type: ignore[union-attr]
    if knowledge:
        meta["knowledge"] = [k for k in meta.get("knowledge") or [] if k.get("id") != knowledge["id"]] + [knowledge]
    form = {"id": mid, "base_model_id": (model or {}).get("base_model_id"),  # type: ignore[union-attr]
            "name": (model or {}).get("name") or name, "meta": meta or {"description": name},  # type: ignore[union-attr]
            "params": (model or {}).get("params") or {},  # type: ignore[union-attr]
            "is_active": (model or {}).get("is_active", True) if active is None else active}  # type: ignore[union-attr]
    http_json(f"{WEBUI}/models/{'model/update' if model else 'create'}", form, headers=auth)


CONTEXT_GUARD_ID = "context_guard"
CONTEXT_GUARD = """\
\"\"\"
title: Context Guard
author: seclm_stack
version: 1.0
description: Leaves out the oldest turns of a long chat so every request fits the model's context window with room left for the answer.
\"\"\"

import json

from pydantic import BaseModel, Field


class Filter:
    class Valves(BaseModel):
        priority: int = Field(default=-100, description="Runs before other filters.")
        default_ctx: int = Field(default=32768, description="Context window in tokens for models not listed below.")
        output_reserve: int = Field(default=8192, description="Tokens kept free for the reply, at most a quarter of the window.")
        context_reserve: int = Field(default=4096, description="Tokens kept free for knowledge passages, web results and tool definitions added after this filter, at most an eighth of the window.")
        chars_per_token: float = Field(default=3.0, description="Characters per token for estimates. Lower is more cautious.")
        models: str = Field(default="{}", description='JSON map of model id to {"ctx": tokens, "system": tokens}. seclm_stack.py writes it.')

    def __init__(self):
        self.valves = self.Valves()

    def _tokens(self, message) -> int:
        if not isinstance(message, dict):
            return 8
        chars, images = 0, 0
        content = message.get("content")
        parts = content if isinstance(content, list) else [content]
        for part in parts:
            if isinstance(part, str):
                chars += len(part)
            elif isinstance(part, dict):
                kind = str(part.get("type", ""))
                if "image" in kind:
                    images += 1
                elif isinstance(part.get("text"), str):
                    chars += len(part["text"])
                else:
                    chars += len(json.dumps(part, ensure_ascii=False))
        if message.get("tool_calls"):
            chars += len(json.dumps(message["tool_calls"], ensure_ascii=False))
        return int(chars / max(self.valves.chars_per_token, 1.0)) + 1024 * images + 8

    def _limits(self, body, model):
        try:
            table = json.loads(self.valves.models or "{}")
        except ValueError:
            table = {}
        ids = [str(body.get("model") or "")]
        info = (model or {}).get("info") or {}
        if info.get("base_model_id"):
            ids.append(str(info["base_model_id"]))
        for mid in ids:
            for key in (mid, mid.split(":")[0]):
                entry = table.get(key)
                if isinstance(entry, dict):
                    return int(entry.get("ctx") or self.valves.default_ctx), int(entry.get("system") or 0)
        return self.valves.default_ctx, 0

    async def _say(self, emit, text):
        if emit:
            await emit({"type": "status", "data": {"description": text, "done": True}})

    async def inlet(self, body: dict, __model__: dict = None, __event_emitter__=None) -> dict:
        messages = body.get("messages")
        if not isinstance(messages, list) or not messages:
            return body
        # Earlier reasoning is not needed for the answer and can run to thousands of tokens a turn.
        for message in messages[:-1]:
            if isinstance(message, dict):
                for key in ("thinking", "reasoning_content", "reasoning"):
                    message.pop(key, None)
        ctx, system = self._limits(body, __model__)
        budget = ctx - system - min(self.valves.output_reserve, ctx // 4) - min(self.valves.context_reserve, ctx // 8)
        budget = max(budget, ctx // 8)
        head = [m for m in messages if isinstance(m, dict) and m.get("role") == "system"]
        rest = [m for m in messages if not (isinstance(m, dict) and m.get("role") == "system")]
        if not rest:
            return body
        used = sum(self._tokens(m) for m in head) + self._tokens(rest[-1])
        keep = [rest[-1]]
        for message in reversed(rest[:-1]):
            size = self._tokens(message)
            if used + size > budget:
                break
            used += size
            keep.append(message)
        keep.reverse()
        while len(keep) > 1 and keep[0].get("role") != "user":
            keep.pop(0)
        dropped = len(rest) - len(keep)
        if dropped:
            body["messages"] = head + keep
            await self._say(__event_emitter__, f"Context guard left out the {dropped} oldest messages so the reply fits. "
                                               "Paste anything from them that this answer needs.")
        if used > budget:
            await self._say(__event_emitter__, f"This message is about {used:,} tokens, more than this model can read "
                                               f"with room to answer ({budget:,}). Send it in parts.")
        return body
"""


def guard_models(state: State) -> dict[str, dict[str, int]]:
    """Context window and persona size for every persona, so the guard leaves room for the system prompt."""
    table: dict[str, dict[str, int]] = {}
    ctx = state.ctx or CTX_CANDIDATES[-1]
    try:
        personas = load_personas()
    except SystemExit as exc:
        log.warning("Persona files could not be read (%s). The context guard uses the built-in sizes.", exc)
        personas = list(BUILTIN_PERSONAS)
    for p in personas:
        table[p.name] = {"ctx": ctx, "system": p.tokens}
    table[CHAT_MODEL.split(":")[0]] = {"ctx": ctx, "system": 0}
    table[CHAT_MODEL] = {"ctx": ctx, "system": 0}
    return table


def install_guard(auth: dict[str, str], state: State) -> None:
    """Install or refresh the Context Guard filter, set its limits, and turn it on for every model."""
    form = {"id": CONTEXT_GUARD_ID, "name": "Context Guard", "content": CONTEXT_GUARD,
            "meta": {"description": "Keeps each request inside the model's context window, leaving room to answer."}}
    try:
        current = http_json(f"{WEBUI}/functions/id/{CONTEXT_GUARD_ID}", headers=auth)
    except urllib.error.HTTPError as exc:
        if exc.code not in (401, 404):
            raise
        current = None
    if current is None:
        current = http_json(f"{WEBUI}/functions/create", form, headers=auth)
    elif current.get("content") != CONTEXT_GUARD:  # type: ignore[union-attr]
        current = http_json(f"{WEBUI}/functions/id/{CONTEXT_GUARD_ID}/update", form, headers=auth)
    http_json(f"{WEBUI}/functions/id/{CONTEXT_GUARD_ID}/valves/update",
              {"default_ctx": state.ctx or CTX_CANDIDATES[-1], "models": json.dumps(guard_models(state))},
              headers=auth)
    current = http_json(f"{WEBUI}/functions/id/{CONTEXT_GUARD_ID}", headers=auth)
    if not current.get("is_active"):  # type: ignore[union-attr]
        http_json(f"{WEBUI}/functions/id/{CONTEXT_GUARD_ID}/toggle", {}, headers=auth)
    if not current.get("is_global"):  # type: ignore[union-attr]
        http_json(f"{WEBUI}/functions/id/{CONTEXT_GUARD_ID}/toggle/global", {}, headers=auth)


def configure_webui(r: Runner, auth: dict[str, str], state: State, kb_name: str = KB_NAME) -> int:
    """Apply the settings Open WebUI keeps in its database. Environment values only seed a new install."""
    if r.dry_run:
        log.info("[dry-run] apply Open WebUI settings: default model, task model, tool limits, web search, "
                 "knowledge, context guard")
        return 0
    cap = tool_cap(state.ctx)
    steps: list[tuple[str, object]] = []

    def admin() -> None:
        # The administrator exists, so nobody else registers.
        admin_config(auth, TOOL_OUTPUT_MAX_CHARS=cap, ENABLE_SIGNUP=False)
        if state.signup:
            state.signup = False
            state.save(r)

    def web() -> None:
        http_json(f"{WEBUI}/retrieval/config/update", {"web": {
            "ENABLE_WEB_SEARCH": True, "WEB_SEARCH_ENGINE": "searxng",
            "SEARXNG_QUERY_URL": "http://searxng:8080/search", "WEB_SEARCH_RESULT_COUNT": 5,
            "WEB_FETCH_MAX_CONTENT_LENGTH": cap}}, headers=auth)

    def tasks() -> None:
        cfg = dict(http_json(f"{WEBUI}/system_model/config", headers=auth))  # type: ignore[arg-type]
        cfg["SYSTEM_MODEL"] = TASK_MODEL
        http_json(f"{WEBUI}/system_model/config/update", cfg, headers=auth)

    def default_model() -> None:
        cfg = dict(http_json(f"{WEBUI}/configs/models", headers=auth))  # type: ignore[arg-type]
        cfg["DEFAULT_MODELS"] = f"{DEFAULT_PERSONA}:latest"
        http_json(f"{WEBUI}/configs/models", cfg, headers=auth)

    def knowledge() -> None:
        listing = http_json(f"{WEBUI}/knowledge/", headers=auth)
        items = listing.get("items", []) if isinstance(listing, dict) else listing
        kb = next((k for k in items if k.get("name") == kb_name), None)
        if not kb:
            raise LookupError(f"no knowledge base named {kb_name} yet")
        for persona in KNOWLEDGE_PERSONAS:
            upsert_model(auth, f"{persona}:latest", persona,
                         knowledge={"id": kb["id"], "name": kb_name, "type": "collection"})

    def hide_embedding() -> None:
        upsert_model(auth, f"{EMBED_MODEL}:latest", EMBED_MODEL, active=False)

    def guard() -> None:
        install_guard(auth, state)

    for label, fn in ((f"sign-up closed; tool output, file view and web fetch limit {cap:,} characters", admin),
                      ("web search through SearXNG", web),
                      (f"background tasks on {TASK_MODEL} (CPU)", tasks),
                      (f"default model {DEFAULT_PERSONA}", default_model),
                      *([(f"knowledge base {kb_name} attached to {', '.join(KNOWLEDGE_PERSONAS)}", knowledge)]
                        if KNOWLEDGE_PERSONAS else []),
                      (f"{EMBED_MODEL} hidden from the model list", hide_embedding),
                      ("context guard on for every model, so long chats keep room to answer", guard)):
        try:
            fn()  # type: ignore[operator]
            log.info("Set %s", label)
        except (urllib.error.URLError, OSError, ValueError, KeyError, LookupError) as exc:
            steps.append((label, exc))
    for label, exc in steps:
        log.warning("Could not set %s (%s). Set it in Settings (click your name, bottom left).", label, exc)
    return 1 if steps else 0


def configure(r: Runner, _args: argparse.Namespace) -> int:
    state = require_stack()
    key = api_key()
    return configure_webui(r, check_key(r, key or ""), state)


def knowledge(r: Runner, args: argparse.Namespace) -> int:
    state = require_stack()
    files = knowledge_files()
    if not files:
        raise SystemExit("No framework files found. Run 'frameworks' first.")
    if r.dry_run:
        log.info("[dry-run] load %d files into knowledge base '%s'%s, then apply the settings", len(files),
                 args.name, f", attach it to {', '.join(KNOWLEDGE_PERSONAS)}" if KNOWLEDGE_PERSONAS else "")
        return 0
    base = WEBUI
    auth = check_key(r, api_key() or "")
    listing = http_json(f"{base}/knowledge/", headers=auth)
    items = listing.get("items", []) if isinstance(listing, dict) else listing
    kb = next((k for k in items if k.get("name") == args.name), None)
    if kb is None:
        kb = http_json(f"{base}/knowledge/create", {"name": args.name, "description":
                       "NIST SP 800-53 Rev. 5, NIST CSF 2.0, UFC security engineering criteria "
                       "and licensed standards"}, headers=auth)
        log.info("Created knowledge base '%s'", args.name)
    kb_id = kb["id"]  # type: ignore[index]
    done: set[str] = set(json.loads(KB_LOG.read_text())) if KB_LOG.exists() else set()
    todo = [f for f in files if upload_key(f) not in done]
    log.info("%d files to upload, %d already done", len(todo), len(done))
    failures = 0
    for i, path in enumerate(todo, 1):
        body, ctype = multipart(path)
        req = urllib.request.Request(f"{base}/files/", data=body, method="POST",
                                     headers={**auth, "Content-Type": ctype, "Accept": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=900) as resp:
                file_id = json.loads(resp.read())["id"]
            for attempt in range(6):   # embedding may still be running; retry the add
                try:
                    http_json(f"{base}/knowledge/{kb_id}/file/add", {"file_id": file_id},
                              headers=auth, timeout=900)
                    break
                except urllib.error.HTTPError as exc:
                    if attempt == 5 or exc.code not in (400, 409, 425, 500):
                        raise
                    time.sleep(2 * (attempt + 1))
            done.add(upload_key(path))
        except (urllib.error.URLError, KeyError, json.JSONDecodeError) as exc:
            failures += 1
            log.warning("Failed %s: %s", upload_key(path), exc)
        if i % 50 == 0 or i == len(todo):
            KB_LOG.write_text(json.dumps(sorted(done)))
            log.info("  %d/%d uploaded", i, len(todo))
    log.info("Knowledge base '%s' holds %d files, %d failures. Re-run to retry failures.",
             args.name, len(done), failures)
    failures += configure_webui(r, auth, state, args.name)
    return 1 if failures else 0


def backup_volume(r: Runner, dest: Path, name: str) -> Path:
    """Tar the open-webui volume into dest/name with file mode 600."""
    state = State.load()
    note_pull(r, state, BACKUP_IMAGE)
    if STATE_FILE.exists():
        state.save(r)
    r.mkdir(dest)
    # tar runs as root inside the container because the volume's files belong to root. The archive
    # is created private (umask 077) and handed to this user, so it never sits readable by others.
    owner = f"{os.getuid()}:{os.getgid()}"
    r.run(["docker", "run", "--rm", "-v", f"{PROJECT}_open-webui:/d:ro", "-v", f"{dest}:/b", BACKUP_IMAGE,
           "sh", "-c", f"umask 077 && tar czf /b/{name} -C /d . && chown {owner} /b/{name} && chmod 600 /b/{name}"])
    log.info("Backup written to %s", dest / name)
    return dest / name


def backup(r: Runner, _args: argparse.Namespace) -> int:
    require_stack()
    backup_volume(r, ROOT / "backups", f"open-webui-{date.today().isoformat()}.tgz")
    return 0


# ---------------------------------------------------------------- NIST split
PARAM = re.compile(r"\{\{\s*insert: param,\s*[^}]+\}\}")


def _short(cid: str) -> str:
    return re.sub(r"\(0*(\d+)\)", r"(\1)", re.sub(r"-0*(\d+)", r"-\1", cid))


def _label(obj: dict) -> str:
    return next((p["value"] for p in obj.get("props", []) if p["name"] == "label"), obj["id"].upper())


def _prose(parts: list | None, depth: int = 0) -> list[str]:
    lines: list[str] = []
    for part in parts or []:
        text = PARAM.sub("[organization-defined value]", part.get("prose", ""))
        lbl = next((p["value"] for p in part.get("props", []) if p["name"] == "label"), "")
        if text or lbl:
            lines.append("  " * max(depth - 1, 0) + f"{lbl} {text}".strip())
        lines.extend(_prose(part.get("parts"), depth + 1))
    return lines


def _emit(ctrl: dict, family: str, outdir: Path) -> int:
    if any(p["name"] == "status" and p["value"] == "withdrawn" for p in ctrl.get("props", [])):
        return 0
    cid = _label(ctrl)
    parts = ctrl.get("parts", [])
    body = [f"# {_short(cid)} {ctrl['title']}", f"Also cited as: {cid}", f"Family: {family}", "", "## Control"]
    body += _prose([p for p in parts if p["name"] == "statement"])
    guidance = [PARAM.sub("[organization-defined value]", p.get("prose", "")) for p in parts if p["name"] == "guidance"]
    if guidance:
        body += ["", "## Discussion", *guidance]
    (outdir / (_short(cid).replace("(", "_").replace(")", "") + ".md")).write_text("\n".join(body) + "\n")
    return 1 + sum(_emit(e, family, outdir) for e in ctrl.get("controls", []))


def download(url: str, dest: Path, timeout: int = 300) -> bool:
    """Fetch url to dest through a temporary file. Returns False instead of raising."""
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (seclm_stack framework fetch)"})
    tmp = dest.with_suffix(dest.suffix + ".part")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp, tmp.open("wb") as out:
            shutil.copyfileobj(resp, out)
        if tmp.stat().st_size == 0:
            raise OSError("empty response")
        tmp.replace(dest)
        return True
    except (urllib.error.URLError, OSError, TimeoutError) as exc:
        log.debug("Download of %s failed: %s", url, exc)
        tmp.unlink(missing_ok=True)
        return False


def xlsx_rows(path: Path) -> list[list[str]]:
    """Every non-empty row of every sheet in an XLSX file, as cell text in column order."""
    m = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    rows: list[list[str]] = []
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        shared: list[str] = []
        if "xl/sharedStrings.xml" in names:
            for si in ET.fromstring(z.read("xl/sharedStrings.xml")).iter(f"{m}si"):
                shared.append("".join(t.text or "" for t in si.iter(f"{m}t")))
        sheets = sorted((n for n in names if re.fullmatch(r"xl/worksheets/sheet\d+\.xml", n)),
                        key=lambda n: int(re.findall(r"\d+", n)[-1]))
        for name in sheets:
            for row in ET.fromstring(z.read(name)).iter(f"{m}row"):
                cells: list[tuple[str, str]] = []
                for c in row.iter(f"{m}c"):
                    col = re.match(r"[A-Z]*", c.get("r", "")).group(0)  # type: ignore[union-attr]
                    v = c.find(f"{m}v")
                    if c.get("t") == "s" and v is not None and v.text:
                        text = shared[int(v.text)]
                    elif c.get("t") == "inlineStr":
                        text = "".join(t.text or "" for t in c.iter(f"{m}t"))
                    else:
                        text = v.text if v is not None and v.text else ""
                    if text.strip():
                        cells.append((col, text.strip()))
                cells.sort(key=lambda kv: (len(kv[0]), kv[0]))
                if cells:
                    rows.append([t for _, t in cells])
    return rows


CSF_SUB = re.compile(r"^([A-Z]{2}\.[A-Z]{2}-\d{2})\s*:?\s*(.*)$", re.S)
CSF_CAT = re.compile(r"\(([A-Z]{2}\.[A-Z]{2})\)")
CSF_FUNC = re.compile(r"^[A-Z ]+\(([A-Z]{2})\)")


def csf_split(xlsx: Path, outdir: Path) -> int:
    """Write one markdown file per CSF 2.0 subcategory. Withdrawn CSF 1.1 elements are skipped."""
    subs: dict[str, dict] = {}
    function = category = ""
    current: str | None = None
    for row in xlsx_rows(xlsx):
        hit = next((CSF_SUB.match(c) for c in row if CSF_SUB.match(c)), None)
        for cell in row:
            if CSF_SUB.match(cell):
                continue
            if CSF_FUNC.match(cell):
                function, current = cell, None
            elif CSF_CAT.search(cell) and not cell.startswith("Ex"):
                category, current = cell, None
        if hit:
            sid, text = hit.group(1), " ".join(hit.group(2).split())
            if "withdrawn" in text.lower()[:60]:
                current = None
                continue
            current = sid
            entry = subs.setdefault(sid, {"text": text, "function": function, "category": category,
                                          "examples": [], "refs": []})
        elif current is None:
            continue
        else:
            entry = subs[current]
        for cell in row:
            if CSF_SUB.match(cell) or cell in (function, category):
                continue
            target = entry["examples"] if re.match(r"^Ex\d+\s*:", cell) else entry["refs"]
            for line in (x.strip() for x in cell.splitlines()):
                if line and line not in target:
                    target.append(line)
    outdir.mkdir(parents=True, exist_ok=True)
    for sid, e in subs.items():
        body = [f"# NIST CSF 2.0 {sid}", f"Function: {e['function']}", f"Category: {e['category']}",
                "", "## Subcategory", f"{sid} {e['text']}"]
        if e["examples"]:
            body += ["", "## Implementation Examples", *[f"- {x}" for x in e["examples"]]]
        if e["refs"]:
            body += ["", "## Informative References", *[f"- {x}" for x in e["refs"]]]
        (outdir / f"{sid.replace('.', '_')}.md").write_text("\n".join(body) + "\n")
    return len(subs)


def fetch_frameworks(r: Runner) -> int:
    """Download and prepare the public framework sources. Failures are reported, not fatal."""
    if r.dry_run:
        log.info("[dry-run] fetch NIST SP 800-53, NIST CSF 2.0 and %d UFC documents into %s",
                 len(UFC_DOCS), ROOT / "data" / "raw")
        log.info("[dry-run] create %s for licensed standards", LICENSED_DIR)
        return 0
    missing: list[str] = []
    try:
        nist_split(r)
    except (urllib.error.URLError, OSError, ValueError, KeyError) as exc:
        missing.append(f"NIST SP 800-53 Rev. 5 OSCAL catalog ({exc})")
    csf_src = ROOT / "data" / "nist_csf_2.0_core.xlsx"
    if csf_src.exists() or download(CSF_URL, csf_src):
        try:
            count = csf_split(csf_src, CSF_DIR)
            log.info("Wrote %d CSF 2.0 subcategory files to %s", count, CSF_DIR)
            if count < 100:
                log.warning("Expected about 106 CSF 2.0 subcategories, found %d. Check %s.", count, csf_src)
        except (zipfile.BadZipFile, ET.ParseError, KeyError, ValueError) as exc:
            csf_src.unlink(missing_ok=True)
            missing.append(f"NIST CSF 2.0 Core, could not be read ({exc})")
    else:
        missing.append(f"NIST CSF 2.0 Core from {CSF_URL}")
    UFC_DIR.mkdir(parents=True, exist_ok=True)
    got = 0
    for name, title in UFC_DOCS:
        dest = UFC_DIR / name
        if dest.exists() or any(download(b + name, dest) for b in UFC_BASES):
            got += 1
        else:
            missing.append(f"{title}  (wbdg.org, save as {dest})")
    log.info("UFC documents present: %d of %d in %s", got, len(UFC_DOCS), UFC_DIR)
    LICENSED_DIR.mkdir(parents=True, exist_ok=True)
    readme = LICENSED_DIR / "README.txt"
    if not readme.exists():
        readme.write_text("Licensed standards go here: EN 50600 parts, ISO/IEC 27001:2022 and 27002:2022,\n"
                          "PCI DSS v4.0.1. PDF, DOCX, MD or TXT. Run './seclm_stack.py knowledge' after\n"
                          "adding files. Their licenses forbid redistribution, so keep them out of git.\n")
    licensed = [f for f in LICENSED_DIR.rglob("*") if f.is_file() and f.suffix.lower() in UPLOAD_TYPES
                and f.name != "README.txt"]
    log.info("Licensed standards in %s: %d file(s)", LICENSED_DIR, len(licensed))
    if missing:
        log.warning("These sources could not be fetched and are not in the knowledge base yet:\n  %s",
                    "\n  ".join(missing))
    return len(missing)


def frameworks(r: Runner, _args: argparse.Namespace) -> int:
    return 1 if fetch_frameworks(r) else 0


def nist_split(r: Runner) -> None:
    src = ROOT / "data" / "NIST_SP-800-53_rev5_catalog.json"
    if r.dry_run:
        log.info("[dry-run] download %s and split into %s", OSCAL_URL, NIST_DIR)
        return
    if not src.exists():
        log.info("Downloading the NIST SP 800-53 Rev. 5 OSCAL catalog")
        src.parent.mkdir(parents=True, exist_ok=True)
        if not download(OSCAL_URL, src):
            raise OSError(f"download from {OSCAL_URL} failed")
    NIST_DIR.mkdir(parents=True, exist_ok=True)
    catalog = json.loads(src.read_text())["catalog"]
    total = sum(_emit(c, g["title"], NIST_DIR) for g in catalog["groups"] for c in g.get("controls", []))
    log.info("Wrote %d control files to %s", total, NIST_DIR)


# ---------------------------------------------------------------- tailnet policy
def acl(r: Runner, args: argparse.Namespace) -> int:
    host = resolve_peer(r, args.host) if args.host else (r.out(["tailscale", "ip", "-4"]) or "").split("\n")[0].strip()
    if not host:
        raise SystemExit("This host has no tailnet address. Pass --host with the stack's tailnet name or 100.x address.")
    policy = {
        "hosts": {"seclm": host},
        "acls": [{"action": "accept", "src": ["autogroup:member"], "dst": ["seclm:443"]}],
    }
    print(json.dumps(policy, indent=2))
    print("""
Merge these entries into the tailnet policy file (admin console, Access controls).
Everything else on the stack listens on 127.0.0.1, so 443 is the only port the
tailnet can reach. The rule only restricts anything once the default allow-all rule
  {"action": "accept", "src": ["*"], "dst": ["*:*"]}
is removed. Removing it blocks every path you have not listed, including SSH
between your devices and use of a device as an exit node, which needs
  {"action": "accept", "src": ["autogroup:member"], "dst": ["autogroup:internet:*"]}
Add a rule for each path you still use before saving.
""")
    return 0


# ---------------------------------------------------------------- uninstall
DOCKER_PACKAGES = ["docker.io", "docker-compose-v2", "docker-ce", "docker-ce-cli", "containerd.io",
                   "docker-buildx-plugin", "docker-compose-plugin", "docker-ce-rootless-extras"]
TOOLKIT_PACKAGES = ["nvidia-container-toolkit", "nvidia-container-toolkit-base",
                    "libnvidia-container-tools", "libnvidia-container1"]
DAEMON_JSON = Path("/etc/docker/daemon.json")
HF_CACHE = Path.home() / ".cache" / "huggingface"


def dir_size(path: Path) -> int:
    total = 0
    for root, _dirs, files in os.walk(path, onerror=lambda _e: None):
        for name in files:
            try:
                total += (Path(root) / name).lstat().st_size
            except OSError:
                pass
    return total


def human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.0f} {unit}"
        n /= 1024
    return f"{n:.1f} TB"


def project_objects(r: Runner, kind: str) -> list[str]:
    """Containers or volumes that Docker Compose created for this project."""
    cmd = (["docker", "ps", "-a", "--format", "{{.Names}}"] if kind == "container"
           else ["docker", "volume", "ls", "--format", "{{.Name}}"])
    out = r.out([*cmd, "--filter", f"label=com.docker.compose.project={PROJECT}"]) or ""
    return [x for x in out.splitlines() if x.strip()]


def volume_sizes(r: Runner) -> dict[str, int]:
    raw = r.out(["docker", "system", "df", "-v", "--format", "{{json .Volumes}}"], timeout=120)
    sizes: dict[str, int] = {}
    try:
        for v in json.loads(raw or "[]") or []:
            m = re.match(r"([\d.]+)\s*([kMGT]?B)", str(v.get("Size", "")))
            if m:
                mult = {"B": 1, "kB": 1e3, "MB": 1e6, "GB": 1e9, "TB": 1e12}[m.group(2)]
                sizes[v["Name"]] = int(float(m.group(1)) * mult)
    except (json.JSONDecodeError, TypeError, KeyError):
        pass
    return sizes


def our_serve_entries(r: Runner, state: State) -> tuple[list[str], bool]:
    """Return the `tailscale serve` off-arguments for forwards this script created."""
    status = serve_status(r)
    if not status:
        # Status unreadable (no sudo cached, not an operator). Fall back to the role.
        guess = {"engine": [f"--tcp={GPU_OLLAMA_PORT}", f"--tcp={MOE_PORT}"], "ui": ["--https=443"],
                 "stack": ["--https=443"]}
        return guess.get(state.role, []), False
    offs: list[str] = []
    for port, cfg in (status.get("TCP") or {}).items():
        fwd = (cfg or {}).get("TCPForward", "")
        if port in (str(GPU_OLLAMA_PORT), str(MOE_PORT)) and fwd == f"127.0.0.1:{port}":
            offs.append(f"--tcp={port}")
    for hostport, cfg in (status.get("Web") or {}).items():
        proxies = {h.get("Proxy", "") for h in ((cfg or {}).get("Handlers") or {}).values()}
        if hostport.endswith(":443") and proxies & {f"http://127.0.0.1:{UI_PORT}",
                                                    f"127.0.0.1:{UI_PORT}"}:
            offs.append("--https=443")
    return sorted(set(offs)), True


def other_containers(r: Runner) -> list[str]:
    names = (r.out(["docker", "ps", "-a", "--format", "{{.Names}}"]) or "").splitlines()
    ours = set(project_objects(r, "container"))
    return [n for n in names if n.strip() and n not in ours]


def read_daemon_json(r: Runner) -> dict | None:
    try:
        raw = DAEMON_JSON.read_text()
    except PermissionError:
        raw = r.out(["sudo", "cat", str(DAEMON_JSON)]) or ""
    except FileNotFoundError:
        return None
    try:
        return json.loads(raw) if raw.strip() else {}
    except json.JSONDecodeError:
        log.warning("%s is not valid JSON, leaving it alone", DAEMON_JSON)
        return None


def remove_toolkit(r: Runner, undo_cgroupfs: bool = False) -> None:
    log.info("Removing the NVIDIA Container Toolkit")
    cfg = read_daemon_json(r)
    ours = cfg is not None and ("nvidia" in (cfg.get("runtimes") or {}) or cfg.get("default-runtime") == "nvidia"
                                or (undo_cgroupfs and CGROUPFS in cfg.get("exec-opts", [])))
    if cfg is not None and ours:
        (cfg.get("runtimes") or {}).pop("nvidia", None)
        if not cfg.get("runtimes"):
            cfg.pop("runtimes", None)
        if cfg.get("default-runtime") == "nvidia":
            cfg.pop("default-runtime")
        if undo_cgroupfs:
            cfg["exec-opts"] = [o for o in cfg.get("exec-opts", []) if o != CGROUPFS]
            if not cfg["exec-opts"]:
                cfg.pop("exec-opts")
        write_daemon_json(r, cfg)
        log.info("Removed the stack's entries from %s (copy kept at %s.seclm-bak)", DAEMON_JSON, DAEMON_JSON)
    r.run(["apt-get", "purge", "-y", *TOOLKIT_PACKAGES], sudo=True, check=False)
    r.run(["rm", "-f", NVIDIA_LIST, NVIDIA_KEYRING], sudo=True)
    r.run(["apt-get", "update"], sudo=True, check=False)
    r.run(["systemctl", "restart", "docker"], sudo=True, check=False)


def remove_docker(r: Runner) -> None:
    log.info("Removing Docker Engine")
    installed = [pkg for pkg in DOCKER_PACKAGES
                 if (r.out(["dpkg-query", "-W", "-f=${Status}", pkg]) or "").endswith("installed")]
    if installed:
        r.run(["apt-get", "purge", "-y", *installed], sudo=True, check=False)
    r.run(["apt-get", "autoremove", "-y"], sudo=True, check=False)
    r.run(["rm", "-rf", "/var/lib/docker", "/var/lib/containerd",
           "/etc/apt/sources.list.d/docker.list", "/etc/apt/keyrings/docker.asc"], sudo=True)
    r.run(["gpasswd", "-d", os.environ.get("USER", getpass.getuser()), "docker"], sudo=True, check=False)


def remove_tree(r: Runner, path: Path) -> None:
    if not path.exists():
        return
    if r.dry_run:
        log.info("[dry-run] rm -rf %s", path)
        return
    failed: list[str] = []
    shutil.rmtree(path, onerror=lambda _f, p, _e: failed.append(p))
    if failed or path.exists():
        log.info("Some files under %s need sudo to remove", path)
        r.run(["rm", "-rf", str(path)], sudo=True)


def confirm(prompt: str) -> bool:
    if not sys.stdin.isatty():
        log.error("No terminal to confirm on. Re-run with --yes to remove without a prompt.")
        return False
    try:
        return input(prompt).strip() == "remove"
    except EOFError:
        return False


def uninstall(r: Runner, args: argparse.Namespace) -> int:
    state = State.load()
    have_docker = shutil.which("docker") is not None
    containers = project_objects(r, "container") if have_docker else []
    volumes = project_objects(r, "volume") if have_docker else []
    vsize = volume_sizes(r) if volumes and not args.keep_data else {}
    serve_offs, serve_known = our_serve_entries(r, state) if shutil.which("tailscale") else ([], True)
    images = [] if args.keep_images or not have_docker else [
        ref for ref in dict.fromkeys([*state.pulled_images, *state.digests.keys(), *state.digests.values()])
        if r.out(["docker", "image", "inspect", "--format", "{{.Id}}", ref]) is not None]
    backup = None
    if "seclm_open-webui" in volumes and not args.keep_data and not args.no_backup:
        backup = Path.home() / f"seclm-final-backup-{date.today().isoformat()}.tgz"
    others = other_containers(r) if have_docker else []

    if args.remove_docker and not state.installed_docker and not args.force:
        log.error("Docker was not installed by this script, so it stays. Add --force to remove it anyway.")
        return 1
    if args.remove_docker and others:
        log.error("Refusing to remove Docker. These containers are not part of the stack: %s",
                  ", ".join(others))
        return 1

    lines = [f"Layout on record    {state.role or 'unknown (no setup.json)'}"]
    if serve_offs:
        lines.append("Tailscale forwards  " + ", ".join(a.split("=")[1] for a in serve_offs)
                     + ("" if serve_known else "  (status unreadable, using the role)"))
    if containers:
        lines.append("Containers          " + ", ".join(containers))
    if volumes:
        if args.keep_data:
            lines.append("Volumes             kept (--keep-data)")
        else:
            lines += [f"Volume              {v}  {human(vsize[v]) if v in vsize else ''}" for v in volumes]
    if images:
        lines += [f"Image               {i}" for i in images]
    if ROOT.exists():
        lines.append(f"Directory           {ROOT}  {human(dir_size(ROOT))}"
                     + ("  kept (--keep-data)" if args.keep_data else ""))
        licensed = [f for f in LICENSED_DIR.rglob("*") if f.is_file() and f.name != "README.txt"] \
            if LICENSED_DIR.is_dir() else []
        if licensed and not args.keep_data:
            lines.append(f"Includes            {len(licensed)} licensed standard file(s) in {LICENSED_DIR}. "
                         "Copy them out first if you have no other copy.")
    if args.purge_hf_cache and HF_CACHE.exists():
        lines.append(f"Hugging Face cache  {HF_CACHE}  {human(dir_size(HF_CACHE))}")
    if args.remove_toolkit:
        lines.append("Package             NVIDIA Container Toolkit, and its entries in daemon.json"
                     + (" (nvidia runtime, cgroupfs driver)" if state.set_cgroupfs else " (nvidia runtime)"))
    elif state.installed_toolkit:
        lines.append("Kept                NVIDIA Container Toolkit (installed by this script; add --remove-toolkit)")
    if args.remove_docker:
        lines.append("Package             Docker Engine, /var/lib/docker and /var/lib/containerd")
    if backup:
        lines.append(f"Backup first        {backup}")
    print("\nseclm uninstall will remove\n  " + "\n  ".join(lines) + "\n")

    work = any([serve_offs, containers, volumes and not args.keep_data, images,
                ROOT.exists() and not args.keep_data, args.purge_hf_cache and HF_CACHE.exists(),
                args.remove_toolkit, args.remove_docker])
    if not work:
        log.info("Nothing from the stack is installed on this host.")
        return 0
    if args.remove_toolkit and others:
        log.warning("Other containers on this host may rely on the GPU runtime: %s", ", ".join(others))
    if not (r.dry_run or args.yes or confirm("Type 'remove' to continue: ")):
        log.info("Nothing removed.")
        return 1

    if backup:
        had_backup_image = r.out(["docker", "image", "inspect", "--format", "{{.Id}}", BACKUP_IMAGE]) is not None
        backup_volume(r, backup.parent, backup.name)
        if not had_backup_image and not args.keep_images and BACKUP_IMAGE not in images:
            images.append(BACKUP_IMAGE)   # pulled just now for the backup

    for off in serve_offs:
        res = r.run(["tailscale", "serve", off, "off"], sudo=True, check=False, capture=True, timeout=60)
        if res.returncode == 0 and not r.dry_run:
            log.info("Removed tailscale serve %s", off)
        else:
            log.warning("tailscale serve %s off failed: %s", off, (res.stderr or res.stdout).strip())

    if containers or volumes:
        down = ["docker", "compose", "-p", PROJECT, "down", "--remove-orphans"]
        if not args.keep_data:
            down.append("--volumes")
        if (STACK / "docker-compose.yml").exists():
            down[4:4] = ["--project-directory", str(STACK), "-f", str(STACK / "docker-compose.yml")]
        r.run(down, check=False)
        # Sweep anything compose could not see, by the project label only.
        left_c = [] if r.dry_run else project_objects(r, "container")
        if left_c:
            r.run(["docker", "rm", "-f", *left_c], check=False)
        left_v = [] if r.dry_run or args.keep_data else project_objects(r, "volume")
        if left_v:
            r.run(["docker", "volume", "rm", *left_v], check=False)

    for ref in images:
        res = r.run(["docker", "rmi", ref], check=False, capture=True)
        if res.returncode and "No such image" not in (res.stderr or ""):
            log.warning("Could not remove %s: %s", ref, (res.stderr or "").strip())

    if args.remove_toolkit:
        remove_toolkit(r, state.set_cgroupfs)
    if args.remove_docker:
        remove_docker(r)
    if args.purge_hf_cache:
        remove_tree(r, HF_CACHE)
    if not args.keep_data:
        remove_tree(r, ROOT)
    elif not r.dry_run and STATE_FILE.exists():
        state.digests, state.pulled_images = {}, []
        state.save(r)

    notes = []
    if backup:
        notes.append(f"The backup at {backup} holds chats and knowledge bases. Delete it once you no longer need it.")
    if state.role in ("engine", "ui"):
        notes.append("This was half of the older two-host layout. Run 'uninstall' on the other host too.")
    notes.append("Remove the stack's entries (seclm, or llm-engine and llm-ui from the older layout) from "
                 "the tailnet policy in the Tailscale admin console.")
    if args.remove_docker:
        notes.append("Log out and back in so the docker group change applies.")
    head = "Dry run, nothing was changed." if r.dry_run else "Done."
    print(f"\n{head}\n  " + "\n  ".join(notes) + "\n")
    return 0


# ---------------------------------------------------------------- updates
def latest_tag(default: str) -> str | None:
    """Newest release tag for a versioned image, from GitHub. None for floating tags or on error."""
    if default not in RELEASES:
        return None
    repo, keep_v = RELEASES[default]
    try:
        rel = http_json(f"https://api.github.com/repos/{repo}/releases/latest", timeout=20,
                        headers={"User-Agent": "seclm_stack", "Accept": "application/vnd.github+json"})
    except (urllib.error.URLError, OSError, ValueError) as exc:
        log.warning("Could not read the latest %s release: %s", repo, exc)
        return None
    name = str(rel.get("tag_name") or "")  # type: ignore[union-attr]
    if not name:
        return None
    return default.rsplit(":", 1)[0] + ":" + (name if keep_v else name.lstrip("v"))


def self_update(r: Runner) -> None:
    """Fast-forward this checkout to the latest commit on its branch, then re-run with the new code."""
    repo = Path(__file__).resolve().parent
    if not (repo / ".git").exists() or os.environ.get("SECLM_UPDATED"):
        return
    if r.out(["git", "-C", str(repo), "status", "--porcelain", "--untracked-files=no"]):
        log.warning("This checkout has local changes, so it was not updated. Commit or discard them first.")
        return
    if r.run(["git", "-C", str(repo), "fetch", "--quiet"], readonly=True, check=False).returncode:
        log.warning("Could not reach the repository. Continuing with the code already here.")
        return
    behind = r.out(["git", "-C", str(repo), "rev-list", "--count", "HEAD..@{u}"]) or "0"
    if behind == "0":
        log.info("seclm_stack is up to date")
        return
    log.info("Pulling %s new commit(s) of seclm_stack", behind)
    r.run(["git", "-C", str(repo), "pull", "--ff-only", "--quiet"])
    if r.dry_run:
        return
    os.environ["SECLM_UPDATED"] = "1"
    sys.stdout.flush()
    os.execv(sys.executable, [sys.executable, *sys.argv])


def restore_volume(r: Runner, backup: Path, volume: str) -> None:
    note = State.load()
    note_pull(r, note, BACKUP_IMAGE)
    r.run(["docker", "run", "--rm", "-v", f"{volume}:/d", "-v", f"{backup.parent}:/b:ro", BACKUP_IMAGE,
           "sh", "-c", f"rm -rf /d/* /d/.[!.]* 2>/dev/null; tar xzf /b/{backup.name} -C /d"])


def apply_stack(r: Runner, state: State) -> bool:
    """Write the compose file, start it and wait until every service answers."""
    r.write(STACK / "docker-compose.yml", render_stack(state))
    compose(r, "up", "-d")
    if r.dry_run:
        return True
    ok = wait_http(f"http://127.0.0.1:{GPU_OLLAMA_PORT}/api/version", "Ollama (GPU)")
    ok &= wait_http(f"http://127.0.0.1:{CPU_OLLAMA_PORT}/api/version", "Ollama (CPU)")
    ok &= wait_http(f"http://127.0.0.1:{UI_PORT}/health", "Open WebUI", timeout=900)
    if state.moe:
        ok &= wait_http(f"http://127.0.0.1:{MOE_PORT}/health", "llama.cpp", timeout=1800, interval=15)
    return ok and container_can_reach(r, "open-webui", "http://searxng:8080/healthz")


def rollback(r: Runner, state: State) -> int:
    saved = state.rollback
    if not saved:
        raise SystemExit("There is no earlier version recorded to roll back to.")
    log.warning("Rolling back to the versions in use before %s", saved.get("date", "the last update"))
    state.images = dict(saved.get("images", {}))
    state.digests.update(saved.get("digests", {}))
    if saved.get("backup"):
        compose(r, "stop", "open-webui")
        restore_volume(r, Path(saved["backup"]), f"{PROJECT}_open-webui")
        log.info("Restored chats, settings and knowledge bases from %s", saved["backup"])
    state.save(r)
    ok = apply_stack(r, state)
    log.info("Rollback %s", "complete" if ok else "applied, but a service did not answer. Check 'status'.")
    return 0 if ok else 1


def update(r: Runner, args: argparse.Namespace) -> int:
    state = require_stack()
    if args.rollback:
        return rollback(r, state)
    if not args.check and not args.no_self_update:
        self_update(r)
    plan: list[tuple[str, str, str]] = []           # default, tag now, tag to move to
    print()
    for default in stack_images(state):
        now = tag_for(state, default)
        newest = latest_tag(default)
        if newest and newest != now:
            plan.append((default, now, newest))
            print(f"  update   {now}  ->  {newest.rsplit(':', 1)[1]}")
        elif now not in state.digests:
            plan.append((default, now, now))
            print(f"  pin      {now}  (new default in this version of the script)")
        elif default in RELEASES and newest is None:
            print(f"  unknown  {now}  (could not read the latest release, left as is)")
        elif default in RELEASES:
            print(f"  current  {now}")
        else:
            plan.append((default, now, now))
            print(f"  check    {now}  (floating tag, re-pulled and compared by digest)")
    print()
    if args.check:
        return 0
    if not args.no_backup:
        backup = backup_volume(r, ROOT / "backups", f"open-webui-pre-update-{time.strftime('%Y%m%d-%H%M%S')}.tgz")
    else:
        backup = None
    state.rollback = {"date": time.strftime("%Y-%m-%d %H:%M"), "images": dict(state.images),
                      "digests": dict(state.digests), "backup": str(backup) if backup else ""}
    before = {d: state.digests.get(tag_for(state, d)) for d, _, _ in plan}
    for default, _now, new in plan:
        if new != default:
            state.images[default] = new
        else:
            state.images.pop(default, None)
    pin_images(r, state, [d for d, _, _ in plan], upgrade=True)
    ensure_cgroupfs(r, state)
    changed = [d for d in before if state.digests.get(tag_for(state, d)) != before[d]]
    state.save(r)
    log.info("%s", f"Restarting with {len(changed)} new image(s)" if changed else
             "Every image is already current. Applying any configuration change.")
    if not apply_stack(r, state):   # compose only recreates containers whose image or settings changed
        log.error("A service did not come back after the update.")
        return rollback(r, state) or 1
    if not args.skip_models:
        api = f"http://127.0.0.1:{GPU_OLLAMA_PORT}"
        pull_model(r, api, CHAT_MODEL)
        if not retune(r, state, api):
            return 1
        build_personas(r, state)
        smoke_test(r, api, DEFAULT_PERSONA, want_gpu=True)
        pull_cpu_models(r)
    key = api_key(interactive=False)
    if key and not r.dry_run:
        configure_webui(r, check_key(r, key), state)
    elif not r.dry_run:
        log.info("Run 'configure' once with an API key so updates can reapply the Open WebUI settings.")
    log.info("Update finished. 'update --rollback' returns to the previous versions%s.",
             " and restores the backup taken first" if backup else "")
    return 0


# ---------------------------------------------------------------- check and main
def check(r: Runner, _args: argparse.Namespace) -> int:
    facts = gather(r)
    problems = report(facts)
    fixable = not facts.docker or not facts.in_docker_group or not facts.ts_ip or \
        (facts.docker and not facts.compose and facts.docker_pkg in COMPOSE_PACKAGE) or \
        (not facts.gpu and facts.gpu_issue in ("mismatch", "no-driver"))
    if fixable:
        log.info("Rows marked FIX are repaired automatically by 'install'.")
    for p in problems:
        log.error(p)
    return 1 if problems else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", help="print changes without making them")
    ap.add_argument("-v", "--verbose", action="store_true")
    top = ap.add_subparsers(dest="cmd", required=True)

    top.add_parser("check", help="read-only preflight").set_defaults(func=check)

    p = top.add_parser("install", help="GPU Ollama, personas, Open WebUI, search, tailnet HTTPS")
    p.add_argument("--ctx", type=int, help="fixed context length (default: the largest that fits on the GPU)")
    p.add_argument("--upgrade", action="store_true", help="re-pull image tags and re-pin digests")
    p.add_argument("--skip-models", action="store_true", help="do not pull models or build personas")
    p.add_argument("--skip-frameworks", action="store_true", help="do not download the framework sources")
    p.add_argument("--no-serve", action="store_true", help="do not run tailscale serve")
    p.add_argument("--reboot", action="store_true", help="reboot automatically after a driver repair")
    p.set_defaults(func=install)

    p = top.add_parser("status", help="GPU, services, model placement, tailnet HTTPS")
    p.add_argument("--fix", action="store_true", help="recreate the Ollama container if it lost the GPU")
    p.set_defaults(func=status)

    top.add_parser("configure", help="apply Open WebUI settings: sign-up, limits, task model, search, "
                   "default model").set_defaults(func=configure)
    p = top.add_parser("knowledge", help="load the Frameworks knowledge base, then apply the settings")
    p.add_argument("--name", default=KB_NAME)
    p.set_defaults(func=knowledge)
    top.add_parser("frameworks", help="download NIST 800-53, CSF 2.0 and UFC sources again").set_defaults(func=frameworks)
    top.add_parser("lock-signup", help="close Open WebUI sign-up").set_defaults(func=lock_signup)
    top.add_parser("backup", help="tar the open-webui volume into ~/seclm/backups").set_defaults(func=backup)

    p = top.add_parser("moe", help="add llama.cpp with Qwen3.6-35B-A3B (needs 64 GB RAM)")
    p.add_argument("--n-cpu-moe", type=int, help="keep experts of N layers in RAM (default all)")
    p.add_argument("--upgrade", action="store_true")
    p.add_argument("--force", action="store_true", help="skip the RAM check")
    p.add_argument("--wait", type=int, default=7200, help="seconds to wait for the model download")
    p.set_defaults(func=moe)

    p = top.add_parser("personas", help="rebuild the personas from ./personas")
    p.add_argument("--list", action="store_true", help="show the personas that would be built, change nothing")
    p.set_defaults(func=personas_cmd)

    p = top.add_parser("update", help="update the repo, images and models (backs up first)")
    p.add_argument("--check", action="store_true", help="show what is newer, change nothing")
    p.add_argument("--rollback", action="store_true", help="return to the versions before the last update")
    p.add_argument("--no-backup", action="store_true", help="skip the pre-update backup")
    p.add_argument("--skip-models", action="store_true", help="do not re-pull models or rebuild personas")
    p.add_argument("--no-self-update", action="store_true", help="do not git pull this repository first")
    p.set_defaults(func=update)

    p = top.add_parser("acl", help="print the tailnet policy entries")
    p.add_argument("--host", help="the stack's tailnet name or 100.x address (default: this host)")
    p.set_defaults(func=acl)

    p = top.add_parser("uninstall", help="remove the stack from this host (also the older two-host layout)")
    p.add_argument("--yes", action="store_true", help="skip the confirmation prompt")
    p.add_argument("--keep-data", action="store_true",
                   help="keep volumes (models, chats, knowledge bases) and ~/seclm")
    p.add_argument("--no-backup", action="store_true", help="do not back up the open-webui volume first")
    p.add_argument("--keep-images", action="store_true", help="keep the pulled container images")
    p.add_argument("--remove-toolkit", action="store_true", help="also remove the NVIDIA Container Toolkit")
    p.add_argument("--remove-docker", action="store_true",
                   help="also remove Docker Engine, only if this script installed it")
    p.add_argument("--force", action="store_true", help="allow --remove-docker when Docker predates the stack")
    p.add_argument("--purge-hf-cache", action="store_true",
                   help="also delete ~/.cache/huggingface (base models from training)")
    p.set_defaults(func=uninstall)

    args = ap.parse_args()
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(levelname)-7s %(message)s")
    if os.geteuid() == 0:
        log.error("Run as your normal user. The script calls sudo only where it needs it.")
        return 1
    r = Runner(args.dry_run)
    try:
        return args.func(r, args)
    except subprocess.CalledProcessError as exc:
        log.error("Command failed (%s): %s", exc.returncode, exc.cmd)
        return exc.returncode or 1
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
