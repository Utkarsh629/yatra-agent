from yatra.llm import document_text, query_text


def test_embedding_text_formats():
    # Exact formats from the Gemini docs; docs and queries must stay consistent.
    assert document_text("Ooty", "Hill station") == "title: Ooty | text: Hill station"
    assert query_text("hills in December") == "task: search result | query: hills in December"
