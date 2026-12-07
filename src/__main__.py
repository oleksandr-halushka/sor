"""The commands of the repository: ``python -m src <fetch|results|demo> [options]``."""

import importlib
import sys

COMMANDS = ("fetch", "results", "demo")

if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
    sys.exit(f"usage: python -m src {{{'|'.join(COMMANDS)}}} [options]")
command = sys.argv.pop(1)
sys.argv[0] = f"python -m src {command}"
raise SystemExit(importlib.import_module(f"src.commands.{command}").main())
