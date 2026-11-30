"""Accept the local MCP server through a real stdio client.

Run with ``HF_HUB_OFFLINE=1 uv run python -m scripts.verify_mcp`` while the
project's Qdrant container is running. This does not call Ollama or write to
the index.
"""

import asyncio
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

from mcp import Client, StdioServerParameters

from app.mcp_server import get_research_tools

ROOT = Path(__file__).resolve().parents[1]
HEEGNET = "ICLR-2026-heegnet-hyperbolic-embeddings-for-eeg-Paper-Conference.pdf"
LATTE = "latte-hyperbolic-lorentz-attention-for-cross-subject-eeg-classification-W7135088472.pdf"
QUESTION = "Which alignment does HEEGNet apply at test time, and why?"
EXPECTED_TOOLS = {
    "get_paper_metadata",
    "search_papers",
    "retrieve_evidence",
    "compare_papers",
}


def _payload(result: Any) -> Any:
    if result.is_error:
        raise AssertionError(f"MCP tool failed: {_error_text(result)}")
    if result.structured_content is not None:
        value = result.structured_content
        # MCP's structured output wraps bare lists in a result object.
        return value.get("result", value) if isinstance(value, dict) else value
    if len(result.content) == 1 and result.content[0].type == "text":
        return json.loads(result.content[0].text)
    raise AssertionError("MCP tool returned no JSON-compatible result")


def _error_text(result: Any) -> str:
    return " ".join(item.text for item in result.content if item.type == "text")


def _sources(items: list[dict[str, Any]]) -> list[tuple[str, int, str]]:
    return [(item["document"], item["page"], item["chunk_id"]) for item in items]


def _same_sources(actual: list[dict[str, Any]], direct: list[dict[str, Any]]) -> None:
    assert _sources(actual) == _sources(direct)
    for received, expected in zip(actual, direct, strict=True):
        for field in ("score", "hybrid_score"):
            assert math.isclose(received[field], expected[field], abs_tol=1e-6)


async def _invalid(client: Client, tool: str, arguments: dict[str, Any], expected: str) -> str:
    result = await client.call_tool(tool, arguments)
    if not result.is_error:
        raise AssertionError(f"{tool} accepted invalid input: {arguments}")
    message = _error_text(result)
    if expected not in message:
        raise AssertionError(f"{tool} error lacks '{expected}': {message}")
    return message[:300]


async def verify() -> dict[str, Any]:
    parameters = StdioServerParameters(
        command=sys.executable,
        args=["-m", "app.mcp_server"],
        cwd=ROOT,
        env={"HF_HUB_OFFLINE": os.getenv("HF_HUB_OFFLINE", "1")},
    )
    async with Client(parameters) as client:
        listed = await client.list_tools()
        names = {tool.name for tool in listed.tools}
        assert names == EXPECTED_TOOLS, f"Unexpected MCP tools: {sorted(names)}"

        invalid = {
            "empty_query": await _invalid(client, "search_papers", {"query": " "}, "1 to 500"),
            "oversized_query": await _invalid(
                client, "retrieve_evidence", {"query": "x" * 501}, "1 to 500"
            ),
            "limit": await _invalid(
                client, "retrieve_evidence", {"query": QUESTION, "limit": 11}, "between 1 and 10"
            ),
            "one_paper": await _invalid(
                client, "compare_papers", {"question": QUESTION, "paper_names": [HEEGNET]},
                "2 or 3",
            ),
            "path": await _invalid(
                client, "get_paper_metadata", {"document": "../paper.pdf"},
                "indexed PDF filename",
            ),
        }

        backend = get_research_tools()
        catalog = {item["document"] for item in backend.store.list_documents()}
        assert HEEGNET in catalog, "HEEGNet is missing from the live index"
        second_paper = LATTE if LATTE in catalog else next(
            name for name in sorted(catalog) if name != HEEGNET
        )

        metadata = _payload(await client.call_tool("get_paper_metadata", {"document": HEEGNET}))
        assert metadata == backend.get_paper_metadata(HEEGNET)

        search_args = {"query": QUESTION, "limit": 5, "document_name": HEEGNET}
        search = _payload(await client.call_tool("search_papers", search_args))
        direct_search = backend.search_papers(QUESTION, limit=5, document_name=HEEGNET)
        _same_sources(search, direct_search)

        evidence_args = {"query": QUESTION, "limit": 10, "document_name": HEEGNET}
        evidence = _payload(await client.call_tool("retrieve_evidence", evidence_args))
        direct_evidence = backend.retrieve_evidence(QUESTION, limit=10, document_name=HEEGNET)
        _same_sources(evidence["evidence"], direct_evidence["evidence"])
        assert [item["text"] for item in evidence["evidence"]] == [
            item["text"] for item in direct_evidence["evidence"]
        ]
        assert all(item["document"] == HEEGNET for item in evidence["evidence"])
        matching = [
            item for item in evidence["evidence"]
            if "test" in item["text"].lower() and "moment alignment" in item["text"].lower()
        ]
        assert matching, "HEEGNet test-time moment-alignment evidence was not retrieved"

        compare_args = {
            "question": QUESTION,
            "paper_names": [HEEGNET, second_paper],
            "limit_per_paper": 1,
        }
        comparison = _payload(await client.call_tool("compare_papers", compare_args))
        direct_comparison = backend.compare_papers(
            QUESTION, [HEEGNET, second_paper], limit_per_paper=1
        )
        assert comparison["requested_documents"] == direct_comparison["requested_documents"]
        assert comparison["missing_documents"] == direct_comparison["missing_documents"]
        assert [item["document"] for item in comparison["papers"]] == [
            item["document"] for item in direct_comparison["papers"]
        ]
        for actual, direct in zip(comparison["papers"], direct_comparison["papers"], strict=True):
            _same_sources(actual["evidence"], direct["evidence"])

        return {
            "tools": sorted(names),
            "invalid_input_feedback": invalid,
            "backend_parity": {
                "metadata": True,
                "search_papers": len(search),
                "retrieve_evidence": len(evidence["evidence"]),
                "compare_papers": [item["document"] for item in comparison["papers"]],
            },
            "heegnet_test_time_evidence": [
                {
                    "document": item["document"],
                    "page": item["page"],
                    "chunk_id": item["chunk_id"],
                    "score": item["score"],
                    "excerpt": item["text"][:500],
                }
                for item in matching[:2]
            ],
        }


def main() -> None:
    print(json.dumps(asyncio.run(verify()), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
