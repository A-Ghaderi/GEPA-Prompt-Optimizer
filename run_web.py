"""
run_web.py
==========
Entry point for the GEPA Prompt Optimizer web UI.

Usage:
    cd /path/to/gepa-prompt-optimizer
    python run_web.py

Then open http://localhost:8000 in your browser.

Options (env vars):
    PORT=8000        HTTP port (default 8000)
    HOST=0.0.0.0     Bind host (default 127.0.0.1)
    RELOAD=1         Enable auto-reload for development

First-time setup:
    pip install -r requirements.txt
"""
import os
import subprocess
import sys

# ── Auto-install web dependencies if missing ──────────────────────────────────
def _check_or_install() -> None:
    missing = []
    for pkg, import_name in [
        ("fastapi",           "fastapi"),
        ("uvicorn[standard]", "uvicorn"),
        ("python-multipart",  "multipart"),
        ("pandas",            "pandas"),
        ("openpyxl",          "openpyxl"),
    ]:
        try:
            __import__(import_name)
        except ImportError:
            missing.append(pkg)
    if missing:
        print(f"  📦  Installing missing web dependencies: {missing}")
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "--quiet"] + missing
        )
        print("  ✅  Dependencies installed.\n")

_check_or_install()

HOST   = os.environ.get("HOST",   "127.0.0.1")
PORT   = int(os.environ.get("PORT",   "8000"))
RELOAD = os.environ.get("RELOAD", "0") in ("1", "true", "yes")

print(f"\n  🌀  GEPA Prompt Optimizer")
print(f"  ─────────────────────────────────────────────")
print(f"  URL  :  http://{HOST}:{PORT}")
print(f"  Mode :  {'development (auto-reload)' if RELOAD else 'production'}")
print(f"  Stop :  Ctrl+C\n")

cmd = [
    sys.executable, "-m", "uvicorn",
    "web.app:app",
    "--host", HOST,
    "--port", str(PORT),
    "--log-level", "info",
]
if RELOAD:
    cmd.append("--reload")

subprocess.run(cmd)
