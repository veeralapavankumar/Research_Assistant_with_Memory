"""One real test case against the Gemini API (free tier): embeddings + a grounded, cited answer.

Run (needs GEMINI_API_KEY in your environment or .env; makes ~3 embedding and 2 answer requests):

    python scripts/gemini_smoke_test.py

No website or backend is needed: a built-in sample page is ingested through the real pipeline (real Gemini
embeddings -> temporary ChromaDB -> retrieval -> real Gemini answer -> citation validation). With ``--offline``
the same script runs against a stand-in server instead of Google (used to check the script itself).

Exit code 0 = everything passed. A WARN means the model behaved differently than instructed (worth a look).
"""
from __future__ import annotations

import argparse
import math
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pydantic import ValidationError  # noqa: E402

from app.config.settings import Settings  # noqa: E402
from app.embeddings.embedding_service import EmbeddingError, EmbeddingService  # noqa: E402
from app.ingestion.ingestion_service import IngestionService  # noqa: E402
from app.ingestion.url_loader import LoadedPage  # noqa: E402
from app.llm.base import LLMError  # noqa: E402
from app.llm.gemini_client import GeminiClient  # noqa: E402
from app.llm.prompt_templates import NOT_FOUND_MESSAGE  # noqa: E402
from app.services.indexing_service import IndexingService  # noqa: E402
from app.services.qa_service import QAService  # noqa: E402
from app.vectorstore.chroma_client import ChromaStore, VectorStoreError  # noqa: E402
from app.vectorstore.retriever import Retriever  # noqa: E402

URL = "https://sample.example/eiffel-tower"
SAMPLE_PARAGRAPHS = [
    "The Eiffel Tower is a wrought-iron lattice tower on the Champ de Mars in Paris, France. It is named after the engineer Gustave Eiffel, whose company designed and built the tower.",
    "The tower was completed in 1889 as the entrance arch to the 1889 World's Fair. At the time of its completion it was the tallest man-made structure in the world.",
    "The Eiffel Tower is 330 metres tall, about the same height as an 81-storey building. Its base is square, measuring 125 metres on each side.",
    "The tower has three levels for visitors, with restaurants on the first and second levels. The top level's upper platform is 276 metres above the ground.",
    "Every seven years the tower is repainted to protect it from rust. The repainting uses about 60 tonnes of paint and takes around 18 months to complete.",
]
SAMPLE_HTML = ("<html><head><title>Eiffel Tower Facts</title></head><body><main><h1>Eiffel Tower Facts</h1>"
               + "".join(f"<p>{p}</p>" for p in SAMPLE_PARAGRAPHS) + "</main></body></html>")


class SampleLoader:
    """Serves the built-in page, so no internet access (other than Gemini) is needed."""

    def load(self, url: str) -> LoadedPage:
        return LoadedPage(url, URL, 200, "text/html", SAMPLE_HTML.encode(), ())


def build(settings: Settings, offline: bool):
    if offline:
        from tests.fakes_llm import extractive_reply
        from tests.gemini_transport import API_KEY, GeminiStandIn, standin_client
        settings = settings.model_copy(update={"gemini_api_key": type(settings.gemini_api_key)(API_KEY)})
        client = standin_client(GeminiStandIn(reply=extractive_reply), API_KEY)
        return settings, EmbeddingService.from_settings(settings, client=client), GeminiClient.from_settings(settings, client=client)
    return settings, EmbeddingService.from_settings(settings), GeminiClient.from_settings(settings)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--offline", action="store_true", help="use a local stand-in instead of the real Gemini API")
    args = parser.parse_args()
    try:
        if args.offline:  # no real key needed: the stand-in server checks a built-in test key
            settings = Settings(_env_file=None, gemini_api_key="offline-placeholder")
        else:
            settings = Settings()  # type: ignore[call-arg]  # reads GEMINI_API_KEY from the environment / .env
    except ValidationError:
        print("GEMINI_API_KEY is not set. Create a free key at https://aistudio.google.com/apikey, then put\n"
              "GEMINI_API_KEY=<your key> in .env (copy .env.example) or export it, and run this again.")
        return 2
    settings = settings.model_copy(update={"chroma_persist_directory": Path(tempfile.mkdtemp()) / "chroma"})
    settings, embedder, llm = build(settings, args.offline)
    failures, warnings = [], []

    def check(label: str, ok: bool, *, warn: bool = False) -> None:
        print(f"  [{'PASS' if ok else ('WARN' if warn else 'FAIL')}] {label}")
        if not ok:
            (warnings if warn else failures).append(label)

    print(f"Mode: {'OFFLINE stand-in' if args.offline else 'LIVE Gemini API'} | answer model: {settings.llm_model} | "
          f"embedding model: {settings.embedding_model} ({settings.embedding_dimensions} dims)")
    try:
        print("\nStep 1: embeddings")
        vectors = embedder.embed_documents(["The Eiffel Tower is in Paris.", "Honey bees dance."])
        norm = math.sqrt(sum(x * x for x in vectors[0]))
        check(f"two vectors of {len(vectors[0])} dimensions", len(vectors) == 2 and len(vectors[0]) == settings.embedding_dimensions)
        check("vectors are normalised (length ~1)", abs(norm - 1.0) < 1e-3)

        print("\nStep 2: ingest a sample page (embeds each passage, stores it in a temporary ChromaDB)")
        store = ChromaStore.from_settings(settings)
        ingestion = IngestionService(loader=SampleLoader(), chunk_size=300, chunk_overlap=60, registry=store)
        indexer = IndexingService(ingestion, embedder, store)
        result = indexer.index_url(URL)
        print(f"    {result.status}: {result.source_title} ({result.chunk_count} passages)")
        check("page ingested and stored", result.status == "new" and store.count() == result.chunk_count > 1)
        retriever = Retriever.from_settings(settings, embedder, store)
        qa = QAService.from_settings(settings, retriever, llm)

        print("\nStep 3: supported question")
        supported = qa.ask("How tall is the Eiffel Tower?")
        print("    " + supported.formatted_answer.replace("\n", "\n    "))
        check("answer found", supported.found)
        check("answer mentions 330 metres", "330" in supported.answer, warn=True)
        check("citation maps to the sample page URL", [s.url for s in supported.sources] == [URL] and "[1]" in supported.answer)
        for note in supported.warnings:
            print(f"    note: {note}")

        print("\nStep 4: unsupported question (retrieval returns passages; the model must decline)")
        unsupported = qa.ask("What is the boiling point of mercury?")
        print(f"    {unsupported.answer!r}")
        check('answer is exactly "Not found in the provided sources."', unsupported.answer == NOT_FOUND_MESSAGE and not unsupported.found, warn=True)
        check("no sources listed", unsupported.sources == [])
    except (EmbeddingError, LLMError, VectorStoreError) as exc:
        print(f"\n  [FAIL] {exc.code}: {exc.message}")
        return 1

    print(f"\n{'ALL CHECKS PASSED' if not failures else 'FAILED: ' + '; '.join(failures)}"
          + (f" ({len(warnings)} warning(s): the model did not follow an instruction exactly)" if warnings and not failures else ""))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
