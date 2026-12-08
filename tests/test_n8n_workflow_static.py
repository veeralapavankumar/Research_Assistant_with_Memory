"""Static checks on the exported workflow JSON (no n8n needed)."""
import json
import re
import sys

from tests.n8n_support import ROOT, WORKFLOW_PATH, load_workflow, node_by_name

WF = load_workflow()
NAMES = [n["name"] for n in WF["nodes"]]


def targets(name):
    return [[c["node"] for c in branch] for branch in WF["connections"].get(name, {}).get("main", [])]


def test_committed_json_matches_the_readable_sources():
    sys.path.insert(0, str(ROOT / "n8n"))
    import build_workflow  # noqa: WPS433
    assert json.loads(WORKFLOW_PATH.read_text(encoding="utf-8")) == build_workflow.build()


def test_requested_flow_order_is_present():
    assert targets("Webhook") == [["Workflow Config"]]
    assert targets("Workflow Config") == [["Validate Request"]]
    assert targets("Validate Request") == [["Request Valid?"]]
    assert targets("Request Valid?") == [["Validate URL List"], ["Return Webhook Response"]]
    assert targets("Validate URL List") == [["Any Valid URLs?"]]
    assert targets("Any Valid URLs?") == [["HTTP Request to Python Backend"], ["Return Webhook Response"]]
    assert targets("HTTP Request to Python Backend") == [["Process Ingestion Response"]]
    assert targets("Process Ingestion Response") == [["Return Webhook Response"]]


def test_every_path_ends_in_one_response_node_and_everything_is_reachable():
    reachable, stack = set(), ["Webhook"]
    while stack:
        n = stack.pop()
        if n not in reachable:
            reachable.add(n)
            stack += [t for branch in targets(n) for t in branch]
    executable = {n["name"] for n in WF["nodes"] if n["type"] != "n8n-nodes-base.stickyNote"}
    assert reachable == executable
    responders = [n for n in WF["nodes"] if n["type"] == "n8n-nodes-base.respondToWebhook"]
    assert len(responders) == 1
    leaves = [n for n in executable if not targets(n)]
    assert leaves == ["Return Webhook Response"]


def test_webhook_is_post_authenticated_and_responds_via_node():
    p = node_by_name(WF, "Webhook")["parameters"]
    assert p["httpMethod"] == "POST" and p["path"] == "ingest-urls"
    assert p["authentication"] == "headerAuth" and p["responseMode"] == "responseNode"
    assert node_by_name(WF, "Webhook")["credentials"]["httpHeaderAuth"]["name"] == "Webhook Shared Secret"


def test_backend_call_targets_ingestion_endpoint_with_timeout_and_no_throw():
    node = node_by_name(WF, "HTTP Request to Python Backend")
    p = node["parameters"]
    assert p["method"] == "POST" and p["url"].endswith("/api/v1/ingestion/urls")
    assert p["options"]["timeout"] == 300_000
    assert p["options"]["response"]["response"] == {"fullResponse": True, "neverError": True, "responseFormat": "json"}
    assert node["onError"] == "continueRegularOutput"
    assert "urls" in p["jsonBody"] and "force" in p["jsonBody"]


def test_workflow_contains_no_secrets_and_no_environment_access():
    text = WORKFLOW_PATH.read_text(encoding="utf-8")
    assert not re.search(r"sk-[A-Za-z0-9_-]{8,}", text)
    assert "$env" not in text and "process.env" not in text and "require(" not in text
    assert not re.search(r'"(value|password|secret|token)"\s*:\s*"[^"]{12,}"', text.replace("http://localhost:8000", ""))
    assert WF["active"] is False  # ships inactive; the operator activates it after creating the credential


def test_export_is_well_formed():
    assert len(NAMES) == len(set(NAMES)) and len({n["id"] for n in WF["nodes"]}) == len(NAMES)
    for n in WF["nodes"]:
        assert {"id", "name", "type", "typeVersion", "position", "parameters"} <= set(n)
    for src, spec in WF["connections"].items():
        assert src in NAMES and all(t in NAMES for branch in spec["main"] for c in branch for t in [c["node"]])
    code_nodes = [n for n in WF["nodes"] if n["type"] == "n8n-nodes-base.code"]
    assert len(code_nodes) == 3 and all(n["parameters"]["jsCode"].strip() for n in code_nodes)
    assert all(n["parameters"]["mode"] == "runOnceForEachItem" for n in code_nodes)


def test_limits_match_the_backend():
    cfg = {a["name"]: a["value"] for a in node_by_name(WF, "Workflow Config")["parameters"]["assignments"]["assignments"]}
    from app.config.settings import Settings
    assert cfg["max_urls"] == Settings(_env_file=None, gemini_api_key="x" * 8).max_urls_per_request
    assert cfg["backend_url"] == "http://localhost:8000"


def test_code_nodes_use_only_plain_javascript_builtins():
    # Real n8n's Code-node sandbox has no URL constructor (found by executing the workflow in n8n 2.35.7).
    for node in WF["nodes"]:
        if node["type"] == "n8n-nodes-base.code":
            code = node["parameters"]["jsCode"]
            assert not re.search(r"\bnew URL\b|\bURL\(|\bfetch\(|\bsetTimeout\b|\bBuffer\b|\bconsole\.", code), node["name"]
