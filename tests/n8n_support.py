"""Helpers for testing the exported n8n workflow."""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any, Optional

ROOT = Path(__file__).resolve().parent.parent
WORKFLOW_PATH = ROOT / "n8n" / "research-ingestion.workflow.json"
HARNESS = ROOT / "tests" / "n8n_harness.js"
NODE = shutil.which("node")


def load_workflow() -> dict[str, Any]:
    return json.loads(WORKFLOW_PATH.read_text(encoding="utf-8"))


def node_by_name(workflow: dict[str, Any], name: str) -> dict[str, Any]:
    return next(n for n in workflow["nodes"] if n["name"] == name)


def run_code_node(name: str, json_input: dict[str, Any], nodes: Optional[dict[str, Any]] = None) -> Any:
    """Execute the *exported* JavaScript of a Code node with Node.js and return its result."""
    code = node_by_name(load_workflow(), name)["parameters"]["jsCode"]
    payload = json.dumps({"code": code, "json": json_input, "nodes": nodes or {}})
    proc = subprocess.run([NODE, str(HARNESS)], input=payload, capture_output=True, text=True, timeout=30)
    if proc.returncode != 0:
        raise RuntimeError(f"code node '{name}' failed: {proc.stderr.strip()[:500]}")
    return json.loads(proc.stdout)
