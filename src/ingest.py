import os
from pathlib import Path
from dotenv import load_dotenv
import time

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.embeddings import Embeddings
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings
from langchain_postgres import PGVector


class NomicOllamaEmbeddings(Embeddings):
    """Adiciona os prefixos de tarefa exigidos pelo Nomic Embed Text."""

    def __init__(self, model: str, base_url: str) -> None:
        self._ollama = OllamaEmbeddings(model=model, base_url=base_url)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._ollama.embed_documents(
            [f"search_document: {text}" for text in texts]
        )

    def embed_query(self, text: str) -> list[float]:
        return self._ollama.embed_query(f"search_query: {text}")

load_dotenv()

for k in ("PGVECTOR_URL", "PGVECTOR_COLLECTION"):
    if not os.getenv(k):
        raise RuntimeError(f"Environment variable {k} is not set")

current_dir = Path(__file__).parent.parent
pdf_path = current_dir / "document.pdf"

if not pdf_path.exists():
    raise FileNotFoundError(f"PDF não encontrado em: {pdf_path}")

print(f"Carregando PDF: {pdf_path}")
if os.getenv("DEBUG_RETRIEVAL", "0").lower() in {"1", "true", "yes"}:
    print(
        "DEBUG: "
        f"collection={os.getenv('PGVECTOR_COLLECTION')!r}, "
        f"embedding_model={os.getenv('OLLAMA_EMBEDDING_MODEL', 'nomic-embed-text-v2-moe')!r}"
    )
docs = PyPDFLoader(str(pdf_path)).load()
print(f"Páginas carregadas: {len(docs)}")

splits = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=150,
    add_start_index=False,
).split_documents(docs)

if not splits:
    raise SystemExit(0)

pages_with_text = {
    doc.metadata["page"]
    for doc in docs
    if doc.page_content.strip() and isinstance(doc.metadata.get("page"), int)
}
pages_with_chunks = {
    doc.metadata["page"]
    for doc in splits
    if isinstance(doc.metadata.get("page"), int)
}
missing_pages = sorted(pages_with_text - pages_with_chunks)
if missing_pages:
    page_numbers = ", ".join(str(page + 1) for page in missing_pages)
    raise RuntimeError(f"Páginas com texto sem chunks: {page_numbers}")
print(f"Páginas com texto incluídas: {len(pages_with_chunks)}/{len(pages_with_text)}")
print(f"Total de chunks gerados: {len(splits)}")

enriched = [
    Document(
        page_content=d.page_content,
        metadata={
            k: v
            for k, v in d.metadata.items()
            if v not in ("", None)
        },
    )
    for d in splits
]

collection_name = os.getenv("PGVECTOR_COLLECTION")
ids = [f"{collection_name}-doc-{i}" for i in range(len(enriched))]

# Embeddings locais via Ollama
embeddings = NomicOllamaEmbeddings(
    model=os.getenv("OLLAMA_EMBEDDING_MODEL", "nomic-embed-text-v2-moe"),
    base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
)

# Armazenamento vetorial no PostgreSQL
store = PGVector(
    embeddings=embeddings,
    collection_name=collection_name,
    connection=os.getenv("PGVECTOR_URL"),
    use_jsonb=True,
    pre_delete_collection=True,
)

batch_size = 20

for start in range(0, len(enriched), batch_size):
    end = start + batch_size

    batch_docs = enriched[start:end]
    batch_ids = ids[start:end]

    store.add_documents(
        documents=batch_docs,
        ids=batch_ids,
    )

    print(f"Processados {min(end, len(enriched))}/{len(enriched)} chunks")

    if end < len(enriched):
        time.sleep(2)

print(f"Documentos carregados: {len(docs)}")
print(f"Chunks armazenados: {len(enriched)}")
print("Embeddings salvos no PostgreSQL com sucesso!")
