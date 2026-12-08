from app.ingestion.content_extractor import extract_content

PAGE = """<!doctype html><html><head><title> My  Page </title>
<style>.x{color:red}</style><script>var secret = 'track';</script></head>
<body class="has-sidebar">
<nav><a href="/">Home</a><a href="/about">About</a></nav>
<div class="cookie-banner">We use cookies. Accept?</div>
<div class="ad-slot">BUY NOW ADVERT</div>
<div id="adsbygoogle">more ads</div>
<main>
 <h1>Main Heading</h1>
 <p>Hello <b>world</b>, this is <a href="#">a link</a>.</p>
 <h2>Section</h2>
 <ul><li>First item</li><li>Second <em>item</em><ul><li>Nested</li></ul></li></ul>
 <table><tr><th>Name</th><th>Value</th></tr><tr><td>alpha</td><td>1</td></tr></table>
 <pre>def f():
    return 1</pre>
 <p hidden>hidden text</p>
 <p style="display: none">invisible</p>
 <span aria-hidden="true">decor</span>
 <!-- a comment -->
</main>
<aside>Related links</aside>
<footer>Copyright footer</footer>
<script>document.write('late')</script>
</body></html>"""


def test_noise_removed_and_content_kept():
    doc = extract_content(PAGE)
    t = doc.text
    for gone in ["Home", "cookies", "ADVERT", "more ads", "hidden text", "invisible", "decor",
                 "Related links", "Copyright", "secret", "color:red", "comment", "late"]:
        assert gone not in t, gone
    assert "Hello world, this is a link." in t


def test_structure_preserved():
    t = extract_content(PAGE).text
    assert "# Main Heading" in t and "## Section" in t
    assert "- First item" in t and "- Second item" in t and "- Nested" in t
    assert "Name | Value" in t and "alpha | 1" in t
    assert "```\ndef f():\n    return 1\n```" in t


def test_title_extraction_and_fallbacks():
    assert extract_content(PAGE).title == "My Page"
    og = '<html><head><meta property="og:title" content="OG Title"></head><body><p>x</p></body></html>'
    assert extract_content(og).title == "OG Title"
    h1 = "<html><body><h1> Only  H1 </h1><p>x</p></body></html>"
    assert extract_content(h1).title == "Only H1"
    assert extract_content("<html><body><p>x</p></body></html>").title is None


def test_body_with_junk_class_is_not_discarded():
    html = '<html><body class="sidebar social"><article><h1>T</h1><p>Real article text here.</p></article></body></html>'
    assert "Real article text here." in extract_content(html).text


def test_wrapper_containing_article_survives_junk_class():
    html = '<html><body><div class="has-sidebar"><div><p>Kept paragraph content.</p></div></div></body></html>'
    assert "Kept paragraph content." in extract_content(html).text


def test_main_preferred_over_chrome_but_falls_back_when_tiny():
    big = "<html><body><div>" + "Body text. " * 50 + "</div><main><p>tiny</p></main></body></html>"
    assert "Body text." in extract_content(big).text
    good = "<html><body><div>menu stuff</div><main><p>" + "Real content. " * 20 + "</p></main></body></html>"
    t = extract_content(good).text
    assert "Real content." in t and "menu stuff" not in t


def test_bytes_input_and_empty_documents():
    assert "héllo" in extract_content("<html><body><p>héllo</p></body></html>".encode("utf-8")).text
    assert extract_content("").text == ""
    assert extract_content("<html><body><script>x()</script></body></html>").text == ""


def test_deeply_nested_markup_is_parsing_error_or_handled():
    from app.ingestion.errors import ParsingError
    html = "<html><body>" + "<div>" * 5000 + "deep text" + "</div>" * 5000 + "</body></html>"
    try:
        out = extract_content(html)
        assert "deep text" in out.text
    except ParsingError:
        pass
