from pathlib import Path

from fastapi import FastAPI, File, UploadFile, HTTPException, Query, Response
from fastapi.responses import JSONResponse

from app.config import CHROMA_PERSIST_DIR
from app.document_ingest import chunk_file
from app.evaluation import detect_hallucination, validate_json_response
from app.llm_client import answer_with_context
from app.agent_manager import analyze_csv, analyze_sqlite
from app.metrics import generate_metrics
from app.prompt_tracker import request_timing_middleware
from app.utils import make_response, ensure_dir
from app.vector_store import DocumentData, create_vector_store, vector_search, keyword_vector_hybrid_search
from app.rag_chain import answer_with_langchain

app = FastAPI(title='Advanced RAG and AI Analyst API')
app.middleware('http')(request_timing_middleware)
APP_ROOT = Path(__file__).resolve().parent
DATA_DIR = ensure_dir(str(APP_ROOT / 'data'))
UPLOADS_DIR = ensure_dir(str(Path(DATA_DIR) / 'uploads'))
ensure_dir(CHROMA_PERSIST_DIR)


@app.get('/')
def health_check():
    return JSONResponse(make_response({'status': 'ok', 'service': 'Advanced RAG and AI Analyst API'}))


@app.post('/ingest')
async def ingest_document(file: UploadFile = File(...), collection: str = 'default'):
    target_path = UPLOADS_DIR + '/' + file.filename
    with open(target_path, 'wb') as f:
        f.write(await file.read())

    if not target_path.lower().endswith(('.pdf', '.txt', '.md')):
        raise HTTPException(status_code=400, detail='Unsupported file type for ingestion.')

    chunks = chunk_file(target_path)
    documents = [DocumentData(content=content, metadata={'source': source}) for content, source in chunks]

    create_vector_store(documents, collection_name=collection)

    return JSONResponse(make_response({'collection': collection, 'chunks': len(chunks)}))


@app.get('/search')
def search(query: str = Query(...), collection: str = 'default', k: int = 5, hybrid: bool = True):
    try:
        if hybrid:
            results = keyword_vector_hybrid_search(query, k=k, collection_name=collection)
        else:
            results = vector_search(query, k=k, collection_name=collection)
        return JSONResponse(make_response({'query': query, 'results': results}))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post('/query')
async def query_documents(question: str, collection: str = 'default'):
    search_results = keyword_vector_hybrid_search(question, collection_name=collection)
    if not search_results:
        raise HTTPException(status_code=404, detail='No relevant documents found.')
    context = '\n\n'.join([item['page_content'] for item in search_results[:3]])
    citations = '\n'.join([f"Source: {item['metadata'].get('source', 'unknown')}" for item in search_results[:3]])
    answer = answer_with_context(question, context, citations)
    evaluation = detect_hallucination(answer['text'], search_results[:3])
    return JSONResponse(make_response({'answer': answer, 'sources': search_results[:3], 'evaluation': evaluation}))


@app.post('/query_chain')
async def query_chain(question: str, collection: str = 'default'):
    answer = answer_with_langchain(question, collection)
    evaluation = detect_hallucination(answer['text'], [])
    return JSONResponse(make_response({'answer': answer, 'evaluation': evaluation}))


@app.get('/metrics')
def metrics_endpoint():
    return Response(content=generate_metrics(), media_type='text/plain; version=0.0.4')


@app.post('/analyze_csv')
async def analyze_csv_endpoint(file: UploadFile = File(...), question: str = Query(...)):
    target_path = UPLOADS_DIR + '/' + file.filename
    with open(target_path, 'wb') as f:
        f.write(await file.read())
    try:
        result = analyze_csv(target_path, question)
        validation = validate_json_response(result['analysis'], ['summary', 'insights', 'actions', 'raw_code', 'error'])
        return JSONResponse(make_response({'result': result, 'validation': validation}))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post('/analyze_sqlite')
async def analyze_sqlite_endpoint(file: UploadFile = File(...), question: str = Query(...)):
    target_path = UPLOADS_DIR + '/' + file.filename
    with open(target_path, 'wb') as f:
        f.write(await file.read())
    if not target_path.lower().endswith(('.db', '.sqlite')):
        raise HTTPException(status_code=400, detail='Unsupported SQLite file.')
    try:
        result = analyze_sqlite(target_path, question)
        return JSONResponse(make_response(result))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
