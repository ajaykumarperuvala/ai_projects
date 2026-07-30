import os
from pathlib import Path

import gradio as gr

from app.document_ingest import chunk_file
from app.llm_client import answer_with_context
from app.vector_store import DocumentData, create_vector_store, keyword_vector_hybrid_search

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / 'data' / 'uploads'
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


def ingest_file(file, collection='default'):
    if file is None:
        return 'No file provided.'
    target_path = Path(file.name)
    with open(target_path, 'wb') as f:
        f.write(file.read())
    chunks = chunk_file(str(target_path))
    documents = [DocumentData(content=content, metadata={'source': source}) for content, source in chunks]
    create_vector_store(documents, collection_name=collection)
    return f'Ingested {len(chunks)} chunks into collection "{collection}".'


def ask_question(question, collection='default'):
    results = keyword_vector_hybrid_search(question, k=5, collection_name=collection)
    if not results:
        return 'No relevant documents found.'
    context = '\n\n'.join([item['page_content'] for item in results[:3]])
    citations = '\n'.join([f"Source: {item['metadata'].get('source', 'unknown')}" for item in results[:3]])
    answer = answer_with_context(question, context, citations)
    return f"Answer:\n{answer['text']}\n\nSources:\n{citations}"


def build_ui():
    with gr.Blocks() as demo:
        gr.Markdown('# Advanced RAG and AI Analyst Demo')
        with gr.Row():
            with gr.Column():
                upload = gr.File(label='Upload PDF/TXT/MD', file_count='single')
                collection = gr.Textbox(value='default', label='Collection Name')
                ingest_btn = gr.Button('Ingest Document')
                ingest_output = gr.Textbox(label='Ingestion Result')
            with gr.Column():
                query = gr.Textbox(label='Ask a question')
                query_btn = gr.Button('Run RAG Query')
                query_output = gr.Textbox(label='Answer')

        ingest_btn.click(ingest_file, inputs=[upload, collection], outputs=ingest_output)
        query_btn.click(ask_question, inputs=[query, collection], outputs=query_output)
    return demo


if __name__ == '__main__':
    build_ui().launch(server_name='0.0.0.0', server_port=7860)
