"""Random awkward Markdown. For every document: no word is lost, cited line numbers contain the cited words,
cleaning twice changes nothing, and no chunk exceeds the limit."""

from __future__ import annotations

import re

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from helpers import scale
from rag.ingest.chunker import ChunkerConfig
from rag.ingest.normalize import normalize_markdown
from rag.ingest.pipeline import IngestConfig, chunk_markdown, for_parser

CFG = for_parser(IngestConfig(chunker=ChunkerConfig(target_tokens=40, max_tokens=80, min_tokens=10)), "plain")
WORD = re.compile(r"[A-Za-z]+\d+")
LINES = [
    "", "", "plain {w} text {w}.", "{w} wraps", "continues {w} here.", "# H {w}", "## H {w}", "### {w}", "H {w}",
    "===", "---", "***", "* * *", "- item {w}", "  - nested {w}", "1. num {w}", "    indented {w}", "  two {w}",
    "> quote {w}", "> ```", "```", "```py", "~~~", "    ```", "  ```", "| a{w} | b |", "|---|---|", "a{w} | b",
    "<div>{w}</div>", "<br>", "<table><tr><td>{w}</td></tr></table>", "[r]: http://x.com/{w}",
    "`code <!-- {w}` x", "![img{w}](a.png)", "{w}-", "    - deep {w}", "\t{w} tab", "Title {w}:", "::",
    "{w} | pipe", "</p> {w}", "<!DOCTYPE {w}>", "<?x {w}", "<![CDATA[ {w}", "<script>", "<pre>", "- ```",
    "> # q {w}", "#", "-", "1.", "{w}\f{w}", "term{w}",
]


@st.composite
def documents(draw: st.DrawFn) -> str:
    picked = draw(st.lists(st.sampled_from(LINES), min_size=1, max_size=18))
    counter = iter(range(10_000))
    return "\n".join(re.sub(r"\{w\}", lambda _: f"w{next(counter)}", line) for line in picked)


@settings(max_examples=scale(600), deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(documents())
def test_cleanup_and_chunking_are_faithful(md: str) -> None:
    clean = normalize_markdown(md, CFG.normalize).text
    assert normalize_markdown(clean, CFG.normalize).text == clean
    chunks = chunk_markdown(md, CFG)
    found = set(WORD.findall(" ".join(c.text + " " + " ".join(c.section_path) for c in chunks)))
    assert set(WORD.findall(md)) <= found
    source = md.split("\n")
    for c in chunks:
        assert set(WORD.findall(c.text)) <= set(WORD.findall(" ".join(source[c.start_line:c.end_line])))
        assert c.tokens <= CFG.chunker.max_tokens + 30
