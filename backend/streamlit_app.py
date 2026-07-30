from pathlib import Path

import streamlit as st

from app.document_ingest import chunk_file
from app.llm_client import answer_with_context
from app.vector_store import DocumentData, create_vector_store, keyword_vector_hybrid_search
from app.agent_manager import analyze_csv, analyze_sqlite

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / 'data' / 'uploads'
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


def save_upload(uploaded_file):
    target_path = UPLOAD_DIR / uploaded_file.name
    with open(target_path, 'wb') as f:
        f.write(uploaded_file.getbuffer())
    return str(target_path)


def main():
    st.title('Advanced RAG & AI Analyst Demo')
    st.markdown('Upload documents, build a vector index, ask RAG questions, and run structured CSV/SQLite analysis.')

    st.sidebar.header('Document Ingestion')
    uploaded_file = st.sidebar.file_uploader('Upload PDF/TXT/MD', type=['pdf', 'txt', 'md'])
    collection = st.sidebar.text_input('Collection', 'default')
    if st.sidebar.button('Ingest Document') and uploaded_file:
        path = save_upload(uploaded_file)
        chunks = chunk_file(path)
        docs = [DocumentData(content=content, metadata={'source': source}) for content, source in chunks]
        create_vector_store(docs, collection_name=collection)
        st.sidebar.success(f'Ingested {len(chunks)} chunks into collection "{collection}".')

    st.sidebar.markdown('---')
    st.sidebar.header('Data Analyst Agent')
    csv_file = st.sidebar.file_uploader('Upload CSV', type=['csv'])
    sql_file = st.sidebar.file_uploader('Upload SQLite DB', type=['db', 'sqlite'])
    data_question = st.sidebar.text_input('Data question')
    if st.sidebar.button('Analyze CSV') and csv_file and data_question:
        path = save_upload(csv_file)
        result = analyze_csv(path, data_question)
        st.sidebar.json(result)
    if st.sidebar.button('Analyze SQLite') and sql_file and data_question:
        path = save_upload(sql_file)
        result = analyze_sqlite(path, data_question)
        st.sidebar.json(result)

    st.header('RAG Search & QA')
    query = st.text_input('Ask a question about ingested documents')
    if st.button('Run RAG Query') and query:
        results = keyword_vector_hybrid_search(query, k=5, collection_name=collection)
        if not results:
            st.warning('No relevant documents found.')
        else:
            context = '\n\n'.join([item['page_content'] for item in results[:3]])
            citations = '\n'.join([f"Source: {item['metadata'].get('source', 'unknown')}" for item in results[:3]])
            answer = answer_with_context(query, context, citations)
            st.subheader('Answer')
            st.write(answer['text'])
            st.subheader('Sources')
            for item in results[:3]:
                st.markdown(f"**{item['metadata'].get('source', 'unknown')}**")
                st.write(item['page_content'][:500] + '...')


if __name__ == '__main__':
    main()
