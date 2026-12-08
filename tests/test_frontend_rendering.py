from frontend.rendering import (
    escape_markdown, format_date, host_of, parse_urls, safe_link, sanitize_markdown, source_lines, status_label, truncate,
)


def test_parse_urls_splits_dedupes_and_cleans():
    text = "https://a.com/x\nhttps://b.com/y, https://a.com/x;  <https://c.com/z>\n\n  \"https://d.com\"  "
    assert parse_urls(text) == ["https://a.com/x", "https://b.com/y", "https://c.com/z", "https://d.com"]
    assert parse_urls("") == [] and parse_urls("   \n ,; ") == [] and parse_urls(None) == []


def test_sanitize_removes_images_and_links_and_escapes_dollars():
    out = sanitize_markdown("![t](https://evil.example/x.png) See [the docs](https://evil.example/a(b)) costs $5 and $10 [1]")
    assert "evil" not in out and "!" not in out
    assert "See the docs costs \\$5 and \\$10 [1]" in out
    assert sanitize_markdown("") == "" and sanitize_markdown(None) == ""
    assert sanitize_markdown("[1] and [2] stay") == "[1] and [2] stay"  # citation markers untouched


def test_safe_link_only_for_http_and_escapes_label():
    assert safe_link("Title", "https://a.com/x") == "[Title](https://a.com/x)"
    assert safe_link("A [b] *c*", "http://a.com") == "[A \\[b\\] \\*c\\*](http://a.com)"
    assert safe_link("Evil", "javascript:alert(1)") == "Evil"
    assert safe_link("Evil", "file:///etc/passwd") == "Evil"
    assert safe_link("Sp", "https://a.com/a b") == "Sp"
    assert safe_link("P", "https://a.com/f(x)") == "[P](https://a.com/f%28x%29)"
    assert safe_link("", "https://a.com") == "[https://a.com](https://a.com)"


def test_source_lines_show_title_and_original_url_as_links():
    lines = source_lines([{"number": 2, "title": "Paris Guide", "url": "https://b.com/paris"}])
    assert lines == ["**[2]** [Paris Guide](https://b.com/paris) \u2014 [https://b.com/paris](https://b.com/paris)"]
    long = source_lines([{"number": 1, "title": "T", "url": "https://x.com/" + "a" * 200}])[0]
    assert "\u2026](https://x.com/" + "a" * 200 + ")" in long  # display truncated, link target intact
    assert source_lines([{"number": 1, "title": "T", "url": "javascript:alert(1)"}]) == ["**[1]** T \u2014 javascript:alert(1)"]  # never a link


def test_misc_helpers():
    assert status_label("new") == ("\u2705", "Added") and status_label("failed")[0] == "\u274c"
    assert status_label("weird") == ("\u2022", "weird")
    assert format_date("2026-11-27T10:00:00+00:00") == "27 Nov 2026" and format_date("") == "" and format_date("garbage") == "garbage"
    assert truncate("a  b\nc", 10) == "a b c" and truncate("x" * 50, 10) == "x" * 9 + "\u2026"
    assert host_of("https://a.com/x?y=1") == "a.com"
    assert escape_markdown("a_b*c[d]") == "a\\_b\\*c\\[d\\]"
