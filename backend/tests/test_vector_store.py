from app import vector_store


class DummyDoc:
    def __init__(self, page_content: str, metadata: dict):
        self.page_content = page_content
        self.metadata = metadata


class DummyStore:
    def similarity_search_with_score(self, query: str, k: int = 1):
        return [(DummyDoc('dummy result', {'source': 'test'}), 0.1)]


def test_vector_search_no_data(monkeypatch):
    monkeypatch.setattr(vector_store, 'load_vector_store', lambda collection_name='default': DummyStore())
    results = vector_store.keyword_vector_hybrid_search('test query', k=1)
    assert isinstance(results, list)
    assert results[0]['page_content'] == 'dummy result'
