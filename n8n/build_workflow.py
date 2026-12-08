"""Builds ``n8n/research-ingestion.workflow.json`` from the sources in ``n8n/code/``.

Run ``python n8n/build_workflow.py`` after editing a ``.js`` file. A test checks that the committed JSON
is exactly what this script produces, so the readable sources and the exported workflow cannot drift apart.
The workflow never contains a secret: the shared secret lives in an n8n Header Auth credential that the
Webhook node only references by name.
"""
from __future__ import annotations

import json
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "research-ingestion.workflow.json"
CREDENTIAL_NAME = "Webhook Shared Secret"
CREDENTIAL_ID = "researchWebhookSecret"
WEBHOOK_PATH = "ingest-urls"
BACKEND_TIMEOUT_MS = 300_000  # whole ingestion batch (sequential fetch + embed per URL)
DEFAULT_BACKEND_URL = "http://localhost:8000"
MAX_URLS = 20  # keep equal to the backend's MAX_URLS_PER_REQUEST

NS = uuid.UUID("6f1f0a52-1b7e-4c63-9c52-2a2f4e0c5e11")


def nid(name: str) -> str:
    return str(uuid.uuid5(NS, name))


def code(name: str, filename: str, position: list[int]) -> dict:
    return {
        "parameters": {"mode": "runOnceForEachItem", "jsCode": (HERE / "code" / filename).read_text(encoding="utf-8")},
        "id": nid(name), "name": name, "type": "n8n-nodes-base.code", "typeVersion": 2, "position": position,
    }


def if_node(name: str, expression: str, position: list[int]) -> dict:
    return {
        "parameters": {
            "conditions": {
                "options": {"caseSensitive": True, "leftValue": "", "typeValidation": "strict", "version": 2},
                "conditions": [{
                    "id": nid(name + "-condition"), "leftValue": expression, "rightValue": "",
                    "operator": {"type": "boolean", "operation": "true", "singleValue": True},
                }],
                "combinator": "and",
            },
            "options": {},
        },
        "id": nid(name), "name": name, "type": "n8n-nodes-base.if", "typeVersion": 2.2, "position": position,
    }


def build() -> dict:
    nodes = [
        {
            "parameters": {"content": (
                "## Research Assistant: URL ingestion webhook\n"
                "POST /webhook/ingest-urls with header X-Webhook-Secret and body {\"urls\": [...]}.\n"
                "Setup: create the Header Auth credential \"Webhook Shared Secret\" (name X-Webhook-Secret), "
                "set backend_url in \"Workflow Config\", then activate. See docs/n8n.md."), "height": 140, "width": 520},
            "id": nid("Setup Note"), "name": "Setup Note", "type": "n8n-nodes-base.stickyNote",
            "typeVersion": 1, "position": [-80, -200],
        },
        {
            "parameters": {
                "httpMethod": "POST", "path": WEBHOOK_PATH, "authentication": "headerAuth",
                "responseMode": "responseNode", "options": {},
            },
            "id": nid("Webhook"), "name": "Webhook", "type": "n8n-nodes-base.webhook", "typeVersion": 2,
            "position": [0, 0], "webhookId": nid("webhook-id"),
            "credentials": {"httpHeaderAuth": {"id": CREDENTIAL_ID, "name": CREDENTIAL_NAME}},
        },
        {
            "parameters": {
                "assignments": {"assignments": [
                    {"id": nid("cfg-backend"), "name": "backend_url", "value": DEFAULT_BACKEND_URL, "type": "string"},
                    {"id": nid("cfg-max"), "name": "max_urls", "value": MAX_URLS, "type": "number"},
                ]},
                "includeOtherFields": True, "options": {},
            },
            "id": nid("Workflow Config"), "name": "Workflow Config", "type": "n8n-nodes-base.set",
            "typeVersion": 3.4, "position": [220, 0],
        },
        code("Validate Request", "validate_request.js", [440, 0]),
        if_node("Request Valid?", "={{ $json.ok }}", [660, 0]),
        code("Validate URL List", "validate_url_list.js", [880, -80]),
        if_node("Any Valid URLs?", "={{ $json.ok }}", [1100, -80]),
        {
            "parameters": {
                "method": "POST",
                "url": "={{ $json.backend_url }}/api/v1/ingestion/urls",
                "sendBody": True, "specifyBody": "json",
                "jsonBody": "={{ JSON.stringify({ urls: $json.urls, force: $json.force }) }}",
                "options": {
                    "timeout": BACKEND_TIMEOUT_MS,
                    "response": {"response": {"fullResponse": True, "neverError": True, "responseFormat": "json"}},
                },
            },
            "id": nid("HTTP Request to Python Backend"), "name": "HTTP Request to Python Backend",
            "type": "n8n-nodes-base.httpRequest", "typeVersion": 4.2, "position": [1320, -160],
            "onError": "continueRegularOutput",
        },
        code("Process Ingestion Response", "process_response.js", [1540, -160]),
        {
            "parameters": {
                "respondWith": "json",
                "responseBody": "={{ JSON.stringify($json.response) }}",
                "options": {"responseCode": "={{ $json.http_status }}"},
            },
            "id": nid("Return Webhook Response"), "name": "Return Webhook Response",
            "type": "n8n-nodes-base.respondToWebhook", "typeVersion": 1.1, "position": [1760, 0],
        },
    ]
    link = lambda *targets: {"main": [[{"node": t, "type": "main", "index": 0}] for t in targets]}  # noqa: E731
    connections = {
        "Webhook": link("Workflow Config"),
        "Workflow Config": link("Validate Request"),
        "Validate Request": link("Request Valid?"),
        "Request Valid?": link("Validate URL List", "Return Webhook Response"),
        "Validate URL List": link("Any Valid URLs?"),
        "Any Valid URLs?": link("HTTP Request to Python Backend", "Return Webhook Response"),
        "HTTP Request to Python Backend": link("Process Ingestion Response"),
        "Process Ingestion Response": link("Return Webhook Response"),
    }
    return {
        "name": "Research Assistant: URL Ingestion",
        "nodes": nodes, "pinData": {}, "connections": connections, "active": False,
        "settings": {"executionOrder": "v1"}, "versionId": nid("version-1"),
        "meta": {"templateCredsSetupCompleted": False}, "id": "researchIngestion", "tags": [],
    }


if __name__ == "__main__":
    OUTPUT.write_text(json.dumps(build(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {OUTPUT}")
