import pytest

from app.llm.prompt_templates import NOT_FOUND_MESSAGE
from app.services.citation_service import CitationService
from app.services.context_builder import SourceContext

SRC = [
    SourceContext(1, "Eiffel Tower", "https://a.com/eiffel", ("a-0", "a-1"), 0.1,
                  "The Eiffel Tower is 330 metres tall and was completed in 1889 for the World's Fair in Paris."),
    SourceContext(2, "Paris Guide", "https://b.com/paris", ("b-0",), 0.2,
                  "Paris is the capital of France and sits on the river Seine. The city has 2,100,000 residents."),
    SourceContext(3, "Louvre", "https://c.com/louvre", ("c-0",), 0.3,
                  "The Louvre is the largest art museum in the world and opened to the public in 1793."),
]
svc = CitationService()


def run(text):
    return svc.process(text, SRC)


def test_valid_citations_map_to_sources_and_sources_block():
    r = run("The tower is 330 metres tall [1]. Paris is the capital of France [2].")
    assert r.found and r.reason is None and r.invalid_citations == []
    assert r.answer == "The tower is 330 metres tall [1]. Paris is the capital of France [2]."
    assert [(c.number, c.title, c.url, c.chunk_ids) for c in r.cited_sources] == [
        (1, "Eiffel Tower", "https://a.com/eiffel", ["a-0", "a-1"]), (2, "Paris Guide", "https://b.com/paris", ["b-0"])]
    assert r.sources_text == "Sources:\n[1] Eiffel Tower \u2014 https://a.com/eiffel\n[2] Paris Guide \u2014 https://b.com/paris"
    assert r.warnings == []


def test_only_cited_sources_listed_and_renumbered_by_first_appearance():
    r = run("The Louvre opened in 1793 [3]. The tower was completed in 1889 [1]. The Louvre is the largest art museum [3].")
    assert r.answer.startswith("The Louvre opened in 1793 [1]. The tower was completed in 1889 [2]. The Louvre is the largest art museum [1].")
    assert [(c.number, c.url) for c in r.cited_sources] == [(1, "https://c.com/louvre"), (2, "https://a.com/eiffel")]
    assert "Paris Guide" not in r.sources_text


def test_invalid_citation_numbers_removed_and_reported_without_artifacts():
    r = run("The tower is 330 metres tall [1] and 500 metres wide [9]. Another claim [0].")
    assert r.found and r.invalid_citations == [0, 9]
    assert "[9]" not in r.answer and "[0]" not in r.answer
    assert "wide. Another claim." in r.answer.replace("  ", " ") and "  " not in r.answer and " ." not in r.answer
    assert any("do not match" in w for w in r.warnings)


def test_grouped_markers_keep_only_valid_numbers():
    r = run("Paris is the capital of France [2, 7] and sits on the Seine [1,2].")
    assert r.answer == "Paris is the capital of France [1] and sits on the Seine [2][1]."
    assert r.invalid_citations == [7]
    assert [c.url for c in r.cited_sources] == ["https://b.com/paris", "https://a.com/eiffel"]


def test_answer_without_valid_citation_is_discarded():
    for text in ["The tower is 330 metres tall.", "The tower is 330 metres tall [7].", "Fact [4][5]."]:
        r = run(text)
        assert not r.found and r.answer == NOT_FOUND_MESSAGE and r.reason == "no_valid_citations"
        assert r.cited_sources == [] and r.sources_text == "" and r.warnings


@pytest.mark.parametrize("text", [
    NOT_FOUND_MESSAGE, "Not found in the provided sources", '"Not found in the provided sources."',
    "  **Not found in the provided sources.**  ", "NOT FOUND IN THE PROVIDED SOURCES.",
    "Not found in the provided sources. However, from my knowledge the tower is 330 m [1].",
])
def test_model_not_found_variants_normalised_to_exact_message(text):
    r = run(text)
    assert not r.found and r.answer == NOT_FOUND_MESSAGE and r.reason == "model_not_found" and r.cited_sources == []


def test_empty_answer():
    for text in ["", "   \n", None]:
        r = run(text)
        assert not r.found and r.reason == "empty_answer" and r.answer == NOT_FOUND_MESSAGE


def test_partial_answer_with_inline_not_found_is_kept():
    r = run("The tower is 330 metres tall [1]. The architect's name: Not found in the provided sources.")
    assert r.found and r.answer.endswith("Not found in the provided sources.")


def test_unknown_urls_are_removed_known_urls_kept():
    r = run("See https://evil.example/fake for details. The tower is 330 metres tall (https://a.com/eiffel) [1].")
    assert "evil.example" not in r.answer and "https://a.com/eiffel" in r.answer
    assert any("Removed 1 URL(s) that were not among the provided sources." == w for w in r.warnings)
    assert not any("evil.example" in w for w in r.warnings)  # hostile URLs are never echoed back
    r2 = run("Source: https://a.com/eiffel/other-page. The tower is 330 metres tall [1].")
    assert "other-page" not in r2.answer


def test_support_warning_for_numbers_missing_from_cited_source():
    r = run("The tower is 450 metres tall [1].")
    assert r.found and any("450" in w and "numbers" in w for w in r.warnings)


def test_support_warning_for_low_overlap_but_not_for_good_paraphrase():
    bad = run("Penguins migrate across Antarctic glaciers during winter months [1].")
    assert any("low wording overlap" in w for w in bad.warnings)
    good = run("The Eiffel Tower, finished in 1889, stands 330 metres tall in Paris [1].")
    assert good.warnings == []
    thousands = run("Paris has 2,100,000 residents [2].")
    assert thousands.warnings == []


def test_warnings_never_modify_the_answer():
    text = "Penguins migrate across Antarctic glaciers during winter months [1]."
    assert run(text).answer == text


def test_marker_like_text_in_other_forms_not_treated_as_citation():
    r = run("The tower [ 1 ] is tall. It is 330 metres tall [1].")
    assert r.found and "[ 1 ]" in r.answer


def test_format_sources_collapses_whitespace():
    c = SourceContext(1, "Two\nLine   Title", "https://x.com/a", ("x",), 0.1, "t")
    assert svc.format_sources([c]) == "Sources:\n[1] Two Line Title \u2014 https://x.com/a"
    assert svc.format_sources([]) == ""
