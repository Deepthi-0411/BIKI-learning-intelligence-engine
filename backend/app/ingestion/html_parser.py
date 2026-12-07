"""Official NASA / ISRO web page -> ordered text units grouped under the page's headings.

Only the main content container is read (``main article`` / ``main`` / ``article``).
Navigation, breadcrumbs, scripts, forms, "On this page" tables of contents, share widgets and
"related" link lists are removed. Headings (h2-h4) start new sections; text is taken from
paragraphs, list items, table rows and definition lists.
"""

from __future__ import annotations

import re
from pathlib import Path

from bs4 import BeautifulSoup, NavigableString, Tag

from app.ingestion.cleaner import clean_text, join_lines
from app.ingestion.units import ParsedDocument, Unit

CONTAINERS = ("main article", "article", "main", "div#content", "body")
NOISE_TAGS = (
    "script",
    "style",
    "noscript",
    "nav",
    "header",
    "footer",
    "form",
    "button",
    "svg",
    "iframe",
    "aside",
)
NOISE_PATTERNS = re.compile(
    r"(?i)(breadcrumb|share|social|related|sidebar|menu|newsletter|cookie|skip|toc|table-of-contents|pagination)"
)
NOISE_LINES = re.compile(
    r"(?i)^(home|on this page:?|>|/|share|print|email|related terms|explore more|keep exploring|"
    r"\d+ min read|article|contents|this article is for students\.?|/\s*activities\s*/.*|[_\-=\s]+)$"
)
# A heading like this ends the article: what follows is promotion or link lists.
END_OF_ARTICLE = re.compile(r"(?i)^(discover more|related|keep exploring|explore more|more about)\b")
BLOCK_TAGS = ("p", "li", "tr", "dt", "dd", "blockquote", "figcaption", "pre")
HEADING_TAGS = ("h1", "h2", "h3", "h4")
MIN_UNIT_CHARS = 25
SPACE_BEFORE_SUP = re.compile(r"(?<=\w) \^")


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:32] or "section"


def _strip_noise(root: Tag) -> None:
    for tag in root.find_all(NOISE_TAGS):
        tag.decompose()
    total = len(root.get_text(" ", strip=True)) or 1
    for tag in root.find_all(True):
        if getattr(tag, "decomposed", False):  # inside an already removed subtree
            continue
        attrs = " ".join([tag.get("id") or "", *(tag.get("class") or [])])
        # ISRO wraps the whole article in <div id="menu" class="menu ...">: never remove
        # an element that holds a large share of the content.
        if attrs and NOISE_PATTERNS.search(attrs) and len(tag.get_text(" ", strip=True)) / total < 0.4:
            tag.decompose()


def _text_of(tag: Tag) -> str:
    if tag.name == "tr":
        cells = [join_lines(clean_text(c.get_text(" ", strip=True))) for c in tag.find_all(["td", "th"])]
        return " | ".join(c for c in cells if c)
    # Superscripts as ^ to match the NCERT text ("m s^-2").
    for sup in tag.find_all("sup"):
        sup.replace_with(NavigableString(f"^{sup.get_text(strip=True)}"))
    text = join_lines(clean_text(tag.get_text(" ", strip=True)))
    return SPACE_BEFORE_SUP.sub("^", text)  # get_text(" ") separates "10" and "^6"


def parse_html_page(path: Path, source_id: str) -> ParsedDocument:
    soup = BeautifulSoup(path.read_bytes(), "lxml")
    page_title = soup.title.get_text(" ", strip=True) if soup.title else None

    root: Tag | None = None
    for selector in CONTAINERS:
        candidate = soup.select_one(selector)
        if candidate is not None and len(candidate.get_text(" ", strip=True)) > 300:
            root = candidate
            break
    if root is None:
        return ParsedDocument(
            source_id=source_id, units=[], title=page_title, warnings=["no content container"]
        )
    _strip_noise(root)

    h1 = root.find("h1") or soup.find("h1")
    doc_title = join_lines(h1.get_text(" ", strip=True)) if h1 else (page_title or source_id)
    section, section_title = "intro", doc_title
    units: list[Unit] = []
    # Table-of-contents entries repeat headings; they are not content.
    headings = {join_lines(h.get_text(" ", strip=True)) for h in root.find_all(HEADING_TAGS)}
    seen: set[str] = set(headings)

    for el in root.find_all([*HEADING_TAGS, *BLOCK_TAGS]):
        if el.name in HEADING_TAGS:
            heading = join_lines(el.get_text(" ", strip=True))
            if END_OF_ARTICLE.match(heading):
                break
            if heading and el.name != "h1" and not NOISE_LINES.match(heading):
                section, section_title = _slug(heading), heading
            continue
        # Skip containers whose text is emitted by a nested block (li > p, td > p).
        if el.find(BLOCK_TAGS):
            continue
        text = _text_of(el)
        if len(text) < MIN_UNIT_CHARS or NOISE_LINES.match(text) or text in seen:
            continue
        seen.add(text)
        units.append(Unit(kind="paragraph", text=text, section=section, section_title=section_title))

    warnings = [] if units else ["no text units extracted"]
    return ParsedDocument(source_id=source_id, units=units, title=doc_title, warnings=warnings)
