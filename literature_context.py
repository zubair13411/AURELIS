"""Live, privacy-preserving PubMed context for AURELIS model outputs.

Only a fixed class/topic query is sent to NCBI. The uploaded image, filename,
probability vector, and any personal information are never transmitted.
"""
from __future__ import annotations

import re
import threading
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import streamlit as st


BASE_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
USER_AGENT = "AURELIS-Research-Context/1.0 (+https://github.com/zubair13411/AURELIS)"
_MIN_REQUEST_INTERVAL = 0.34
_REQUEST_LOCK = threading.Lock()
_LAST_REQUEST_AT = 0.0


def _query_for_class(class_name: str) -> str:
    normalized = str(class_name).strip().upper()
    if normalized == "PNEUMONIA":
        return (
            'pneumonia[Title/Abstract] AND '
            '("chest radiograph"[Title/Abstract] OR "chest x-ray"[Title/Abstract] '
            'OR "chest x ray"[Title/Abstract])'
        )
    if normalized == "NORMAL":
        return (
            '("normal chest radiograph"[Title/Abstract] OR "normal chest x-ray"[Title/Abstract]) '
            'AND (interpretation[Title/Abstract] OR artificial intelligence[Title/Abstract] '
            'OR deep learning[Title/Abstract])'
        )
    if normalized == "FOUNDATION":
        return (
            '("self-supervised learning"[Title/Abstract] OR "representation learning"[Title/Abstract]) '
            'AND ("medical imaging"[Title/Abstract] OR radiology[Title/Abstract] '
            'OR "chest radiograph"[Title/Abstract])'
        )
    raise ValueError("Live literature context supports fixed NORMAL, PNEUMONIA and FOUNDATION topics.")


def _get(url: str) -> bytes:
    global _LAST_REQUEST_AT
    request = Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/xml, application/json"})
    with _REQUEST_LOCK:
        elapsed = time.monotonic() - _LAST_REQUEST_AT
        if elapsed < _MIN_REQUEST_INTERVAL:
            time.sleep(_MIN_REQUEST_INTERVAL - elapsed)
        with urlopen(request, timeout=12) as response:
            payload = response.read(3 * 1024 * 1024 + 1)
        _LAST_REQUEST_AT = time.monotonic()
    if len(payload) > 3 * 1024 * 1024:
        raise ValueError("PubMed response exceeded the configured size limit.")
    return payload


def _node_text(element: ET.Element | None) -> str:
    if element is None:
        return ""
    return " ".join(part.strip() for part in element.itertext() if part.strip())


def _year(article: ET.Element) -> str:
    date_node = article.find(".//Article/Journal/JournalIssue/PubDate")
    if date_node is not None:
        year = date_node.findtext("Year") or date_node.findtext("MedlineDate") or ""
        match = re.search(r"\b(19|20)\d{2}\b", year)
        if match:
            return match.group(0)
    return ""


def _abstract(article: ET.Element) -> str:
    nodes = article.findall(".//Article/Abstract/AbstractText")
    parts = []
    for node in nodes:
        label = node.attrib.get("Label") or node.attrib.get("NlmCategory") or ""
        text = _node_text(node)
        if text:
            parts.append((label + ": " if label else "") + text)
    joined = " ".join(parts)
    if not joined:
        return "No abstract text was supplied in this PubMed record."
    joined = re.sub(r"\s+", " ", joined).strip()
    if len(joined) <= 520:
        return joined
    return joined[:517].rsplit(" ", 1)[0] + "..."


def _parse_articles(xml_bytes: bytes) -> list[dict]:
    root = ET.fromstring(xml_bytes)
    articles = []
    for node in root.findall(".//PubmedArticle"):
        pmid = _node_text(node.find(".//PMID"))
        article_node = node.find(".//Article")
        if not pmid or article_node is None:
            continue
        title = _node_text(article_node.find("ArticleTitle")) or "Untitled PubMed record"
        authors = []
        for author in article_node.findall(".//AuthorList/Author")[:4]:
            collective = _node_text(author.find("CollectiveName"))
            if collective:
                authors.append(collective)
            else:
                name = " ".join(
                    part for part in [
                        _node_text(author.find("ForeName")),
                        _node_text(author.find("LastName")),
                    ] if part
                )
                if name:
                    authors.append(name)
        journal = _node_text(article_node.find("Journal/Title"))
        articles.append({
            "pmid": pmid,
            "title": title,
            "authors": ", ".join(authors) if authors else "Authors not listed",
            "journal": journal,
            "year": _year(node),
            "abstract": _abstract(node),
            "url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
        })
    return articles


@st.cache_data(ttl=21600, show_spinner=False)
def search_recent_literature(class_name: str, max_results: int = 3) -> dict:
    """Search recent PubMed records at runtime, cached for six hours per class."""
    query = _query_for_class(class_name)
    current_year = datetime.now(timezone.utc).year
    parameters = urlencode({
        "db": "pubmed",
        "term": query,
        "retmax": max(1, min(int(max_results), 5)),
        "retmode": "json",
        "sort": "pub date",
        "datetype": "pdat",
        "mindate": f"{current_year - 4}/01/01",
        "maxdate": f"{current_year}/12/31",
        "tool": "AURELIS",
    })
    search_url = f"{BASE_URL}/esearch.fcgi?{parameters}"
    search_payload = _get(search_url)
    import json
    payload = json.loads(search_payload.decode("utf-8"))
    ids = payload.get("esearchresult", {}).get("idlist", [])
    count = int(payload.get("esearchresult", {}).get("count", 0))
    if not ids:
        return {
            "class_name": class_name,
            "query": query,
            "retrieved_at": datetime.now(timezone.utc).isoformat(),
            "total_hits": count,
            "articles": [],
        }
    fetch_parameters = urlencode({"db": "pubmed", "id": ",".join(ids), "retmode": "xml", "tool": "AURELIS"})
    articles = _parse_articles(_get(f"{BASE_URL}/efetch.fcgi?{fetch_parameters}"))
    return {
        "class_name": class_name,
        "query": query,
        "retrieved_at": datetime.now(timezone.utc).isoformat(),
        "total_hits": count,
        "articles": articles,
    }


def render_live_literature_context(class_name: str) -> None:
    """Render cached PubMed records; fetch only after an explicit user request."""
    normalized = str(class_name).strip().upper()
    state_key = f"aurelis_literature_context_{normalized}"
    with st.expander(f"Live research context · {normalized}", expanded=False):
        st.caption(
            "Recent PubMed records retrieved for the matching research topic. "
            "The search sends only a fixed topic query; your image, filename and model scores stay on AURELIS."
        )
        if state_key not in st.session_state:
            st.caption("Live literature is optional and will not slow down image analysis or page navigation.")
            if st.button(
                "Load recent PubMed research",
                key=f"aurelis_literature_load_{normalized}",
            ):
                try:
                    with st.spinner("Searching recent PubMed literature..."):
                        st.session_state[state_key] = {
                            "result": search_recent_literature(normalized),
                            "error": None,
                        }
                except Exception as error:
                    st.session_state[state_key] = {
                        "result": None,
                        "error": type(error).__name__,
                    }
        saved = st.session_state.get(state_key)
        if saved is None:
            return
        if saved.get("error"):
            st.caption(f"Live literature search is temporarily unavailable ({saved['error']}).")
            return
        result = saved.get("result") or {}
        if not result.get("articles"):
            st.caption("No matching recent PubMed records were returned for this topic.")
            return
        st.caption(
            f"Source: PubMed / NCBI · {result['total_hits']} matching record(s) indexed · "
            f"showing {len(result['articles'])} recent result(s) · retrieved {result['retrieved_at'][:10]}."
        )
        for article in result["articles"]:
            st.markdown(f"**[{article['title']}]({article['url']})**")
            meta = " · ".join(part for part in [article["authors"], article["journal"], article["year"], f"PMID {article['pmid']}"] if part)
            st.caption(meta)
            st.write(article["abstract"])
