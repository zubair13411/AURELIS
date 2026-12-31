import json
from urllib.parse import parse_qs, urlparse

import literature_context


class FakeResponse:
    def __init__(self, payload: bytes):
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def read(self, _limit=-1):
        return self.payload


def test_literature_search_sends_only_fixed_class_query_and_parses_pubmed(monkeypatch):
    search_payload = json.dumps({"esearchresult": {"count": "1", "idlist": ["12345678"]}}).encode()
    fetch_payload = b"""
    <PubmedArticleSet>
      <PubmedArticle>
        <MedlineCitation>
          <PMID>12345678</PMID>
          <Article>
            <ArticleTitle>Chest radiography and image analysis</ArticleTitle>
            <Journal><Title>Journal of Imaging</Title><JournalIssue><PubDate><Year>2025</Year></PubDate></JournalIssue></Journal>
            <AuthorList><Author><ForeName>Ada</ForeName><LastName>Researcher</LastName></Author></AuthorList>
            <Abstract><AbstractText>First abstract sentence. Second abstract sentence.</AbstractText></Abstract>
          </Article>
        </MedlineCitation>
      </PubmedArticle>
    </PubmedArticleSet>
    """
    requested = []
    responses = iter([search_payload, fetch_payload])

    def fake_urlopen(request, timeout):
        requested.append((request.full_url, timeout))
        return FakeResponse(next(responses))

    monkeypatch.setattr(literature_context, "urlopen", fake_urlopen)
    monkeypatch.setattr(literature_context.time, "sleep", lambda _seconds: None)
    monkeypatch.setattr(literature_context.search_recent_literature, "clear", lambda: None, raising=False)

    result = literature_context.search_recent_literature.__wrapped__("PNEUMONIA", 1)
    assert result["total_hits"] == 1
    assert result["articles"][0]["pmid"] == "12345678"
    assert result["articles"][0]["year"] == "2025"
    assert result["articles"][0]["title"] == "Chest radiography and image analysis"
    assert "pneumonia" in parse_qs(urlparse(requested[0][0]).query)["term"][0].lower()
    assert len(requested) == 2


def test_literature_search_rejects_free_text_class_terms():
    import pytest

    with pytest.raises(ValueError):
        literature_context._query_for_class("someone's private x-ray filename")



def test_literature_search_supports_fixed_foundation_topic_query():
    query = literature_context._query_for_class("FOUNDATION")
    assert "self-supervised learning" in query
    assert "medical imaging" in query



def test_closed_literature_expander_does_not_search_until_button_clicked():
    import inspect

    source = inspect.getsource(literature_context.render_live_literature_context)
    assert "Load recent PubMed research" in source
    search_call = source.index("search_recent_literature(normalized)")
    button_gate = source.index('if st.button(')
    assert search_call > button_gate
    assert "@st.cache_data(ttl=21600" in inspect.getsource(literature_context)
