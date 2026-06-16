from __future__ import annotations

import json
import logging
import re
from dataclasses import asdict, dataclass
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np

from app.core.config_loader import get_settings

logger = logging.getLogger(__name__)


class KnowledgeBaseError(RuntimeError):
    pass


@dataclass
class KBChunk:
    chunk_id: str
    title: str
    content: str
    source_file: str
    page_number: int
    chunk_index: int
    product_name: str | None = None
    section_heading: str | None = None

    def to_result(self, relevance_score: float) -> dict[str, Any]:
        return {
            "title": self.title,
            "content": self.content,
            "source_file": self.source_file,
            "page_number": self.page_number,
            "chunk_index": self.chunk_index,
            "product_name": self.product_name,
            "section_heading": self.section_heading,
            "chunk_id": self.chunk_id,
            "relevance_score": round(float(relevance_score), 4),
        }


class KnowledgeBaseService:
    """FAISS-backed knowledge base service.

    The previous implementation used hardcoded in-memory documents. This service
    stores uploaded PDF content as embeddings in a local FAISS index and retrieves
    relevant chunks for the Knowledge Base Agent.
    """

    INDEX_FILE = "index.faiss"
    DOCSTORE_FILE = "docstore.json"
    MANIFEST_FILE = "manifest.json"

    def __init__(self) -> None:
        self.settings = get_settings()
        self.index_dir = self.settings.resolved_kb_faiss_index_dir
        self.index_dir.mkdir(parents=True, exist_ok=True)

    @property
    def index_path(self) -> Path:
        return self.index_dir / self.INDEX_FILE

    @property
    def docstore_path(self) -> Path:
        return self.index_dir / self.DOCSTORE_FILE

    @property
    def manifest_path(self) -> Path:
        return self.index_dir / self.MANIFEST_FILE

    def ingest_pdf(self, pdf_bytes: bytes, *, source_filename: str, replace_existing: bool = True) -> dict[str, Any]:
        if not pdf_bytes:
            raise KnowledgeBaseError("Uploaded PDF file is empty.")
        if not source_filename.lower().endswith(".pdf"):
            raise KnowledgeBaseError("Only PDF files are supported for knowledge-base ingestion.")

        pages = self._extract_pdf_pages(pdf_bytes)
        chunks = self._pages_to_chunks(pages, source_filename=source_filename)
        if not chunks:
            raise KnowledgeBaseError("No extractable text was found in the uploaded PDF.")

        existing_chunks: list[KBChunk] = []
        if not replace_existing and self.docstore_path.exists():
            existing_chunks = self._load_chunks()

        all_chunks = existing_chunks + chunks
        vectors = self._embed_documents([chunk.content for chunk in all_chunks])
        index = self._build_faiss_index(vectors)
        self._write_index(index)
        self._save_chunks(all_chunks)
        self._save_manifest(
            {
                "status": "ready",
                "embedding_model": self.settings.openai_embedding_model,
                "source_filename": source_filename,
                "replace_existing": replace_existing,
                "new_chunks": len(chunks),
                "total_chunks": len(all_chunks),
                "pages_processed": len(pages),
                "index_dir": str(self.index_dir),
            }
        )
        logger.info("FAISS KB ingestion completed: %s chunks from %s", len(chunks), source_filename)
        return self.status() | {"new_chunks": len(chunks), "pages_processed": len(pages), "source_filename": source_filename}

    def search(self, query: str, *, metadata: dict[str, Any] | None = None, limit: int | None = None) -> list[dict[str, Any]]:
        if not self.index_path.exists() or not self.docstore_path.exists():
            logger.warning("FAISS KB search requested but index/docstore does not exist. Ingest a PDF first.")
            return []

        chunks = self._load_chunks()
        if not chunks:
            return []

        index = self._read_index()
        top_k = limit or self.settings.kb_search_top_k
        enhanced_query = self._build_retrieval_query(query, metadata or {})
        query_vector = self._embed_query(enhanced_query)
        scores, indices = index.search(query_vector, min(top_k, len(chunks)))

        results: list[dict[str, Any]] = []
        for score, idx in zip(scores[0], indices[0], strict=False):
            if idx < 0 or idx >= len(chunks):
                continue
            results.append(chunks[idx].to_result(float(score)))
        return results

    def status(self) -> dict[str, Any]:
        chunks = self._load_chunks() if self.docstore_path.exists() else []
        manifest = self._load_manifest()
        return {
            "status": "ready" if self.index_path.exists() and self.docstore_path.exists() else "empty",
            "index_exists": self.index_path.exists(),
            "docstore_exists": self.docstore_path.exists(),
            "index_dir": str(self.index_dir),
            "total_chunks": len(chunks),
            "embedding_model": self.settings.openai_embedding_model,
            "chunk_size": self.settings.kb_chunk_size,
            "chunk_overlap": self.settings.kb_chunk_overlap,
            "search_top_k": self.settings.kb_search_top_k,
            "manifest": manifest,
        }

    def clear(self) -> dict[str, Any]:
        for path in [self.index_path, self.docstore_path, self.manifest_path]:
            if path.exists():
                path.unlink()
        return self.status()

    def _extract_pdf_pages(self, pdf_bytes: bytes) -> list[dict[str, Any]]:
        try:
            from pypdf import PdfReader
        except Exception as exc:  # pragma: no cover - dependency install issue
            raise KnowledgeBaseError("pypdf is not installed. Run: pip install -r requirements.txt") from exc

        try:
            reader = PdfReader(BytesIO(pdf_bytes))
        except Exception as exc:
            raise KnowledgeBaseError(f"Unable to read PDF file: {exc}") from exc

        pages = []
        for idx, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            text = self._clean_text(text)
            if text:
                pages.append({"page_number": idx, "text": text})
        return pages

    def _pages_to_chunks(self, pages: list[dict[str, Any]], *, source_filename: str) -> list[KBChunk]:
        chunks: list[KBChunk] = []
        current_product: str | None = None
        for page in pages:
            page_number = int(page["page_number"])
            page_text = str(page["text"])
            for chunk_index, chunk_text in enumerate(self._split_text(page_text), start=1):
                detected_product = self._detect_product_name(chunk_text) or current_product
                if detected_product:
                    current_product = detected_product
                heading = self._detect_section_heading(chunk_text)
                product_for_title = detected_product or "Product knowledge"
                chunk_id = f"{Path(source_filename).stem}-p{page_number}-c{chunk_index}"
                chunks.append(
                    KBChunk(
                        chunk_id=chunk_id,
                        title=f"{product_for_title} - page {page_number}, chunk {chunk_index}",
                        content=chunk_text,
                        source_file=source_filename,
                        page_number=page_number,
                        chunk_index=chunk_index,
                        product_name=detected_product,
                        section_heading=heading,
                    )
                )
        return chunks

    def _split_text(self, text: str) -> list[str]:
        chunk_size = self.settings.kb_chunk_size
        overlap = self.settings.kb_chunk_overlap
        if len(text) <= chunk_size:
            return [text]

        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
        chunks: list[str] = []
        current = ""
        for paragraph in paragraphs:
            if len(paragraph) > chunk_size:
                if current:
                    chunks.append(current.strip())
                    current = ""
                chunks.extend(self._split_long_text(paragraph, chunk_size, overlap))
                continue
            if len(current) + len(paragraph) + 2 <= chunk_size:
                current = f"{current}\n\n{paragraph}".strip()
            else:
                chunks.append(current.strip())
                overlap_text = current[-overlap:] if overlap > 0 else ""
                current = f"{overlap_text}\n\n{paragraph}".strip()
        if current.strip():
            chunks.append(current.strip())
        return [chunk for chunk in chunks if chunk]

    @staticmethod
    def _split_long_text(text: str, chunk_size: int, overlap: int) -> list[str]:
        chunks = []
        start = 0
        while start < len(text):
            end = min(len(text), start + chunk_size)
            chunks.append(text[start:end].strip())
            if end >= len(text):
                break
            start = max(0, end - overlap)
        return chunks

    @staticmethod
    def _clean_text(text: str) -> str:
        text = text.replace("\x00", " ")
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip()

    @staticmethod
    def _detect_product_name(text: str) -> str | None:
        lowered = text.lower()
        if "lexisnexis practical guidance" in lowered or "practical guidance" in lowered:
            return "LexisNexis Practical Guidance"
        if "lex machina" in lowered:
            return "Lex Machina"
        if "nexis diligence+" in lowered or "nexis diligence plus" in lowered or "nexis diligence" in lowered:
            return "Nexis Diligence+"
        if "nexis dossier" in lowered:
            return "Nexis Dossier"
        return None

    @staticmethod
    def _detect_section_heading(text: str) -> str | None:
        for line in text.splitlines():
            candidate = line.strip()
            if 5 <= len(candidate) <= 90 and not candidate.endswith("."):
                return candidate
        return None

    def _build_retrieval_query(self, query: str, metadata: dict[str, Any]) -> str:
        metadata_parts = []
        for key in ["intent_key", "intent_label", "sentiment", "urgency", "platform", "user_type", "mention", "hashtags"]:
            value = metadata.get(key)
            if value:
                metadata_parts.append(f"{key}: {value}")
        if metadata_parts:
            return f"{query}\n\nMetadata signals:\n" + "\n".join(metadata_parts)
        return query

    def _embedding_client(self):
        if not self.settings.openai_api_key:
            raise KnowledgeBaseError(
                "OPENAI_API_KEY is not configured. FAISS ingestion/search requires embeddings."
            )
        try:
            from langchain_openai import OpenAIEmbeddings
        except Exception as exc:  # pragma: no cover - dependency install issue
            raise KnowledgeBaseError("langchain-openai is not installed. Run: pip install -r requirements.txt") from exc
        return OpenAIEmbeddings(model=self.settings.openai_embedding_model, api_key=self.settings.openai_api_key)

    def _embed_documents(self, texts: list[str]) -> np.ndarray:
        try:
            vectors = self._embedding_client().embed_documents(texts)
        except Exception as exc:
            raise KnowledgeBaseError(f"Unable to generate embeddings for PDF chunks: {exc}") from exc
        return self._normalize_vectors(np.array(vectors, dtype="float32"))

    def _embed_query(self, query: str) -> np.ndarray:
        try:
            vector = self._embedding_client().embed_query(query)
        except Exception as exc:
            raise KnowledgeBaseError(f"Unable to generate query embedding: {exc}") from exc
        return self._normalize_vectors(np.array([vector], dtype="float32"))

    @staticmethod
    def _normalize_vectors(vectors: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return vectors / norms

    def _build_faiss_index(self, vectors: np.ndarray):
        try:
            import faiss
        except Exception as exc:  # pragma: no cover - dependency install issue
            raise KnowledgeBaseError("faiss-cpu is not installed. Run: pip install -r requirements.txt") from exc
        dimension = vectors.shape[1]
        index = faiss.IndexFlatIP(dimension)
        index.add(vectors)
        return index

    def _write_index(self, index) -> None:
        try:
            import faiss
        except Exception as exc:  # pragma: no cover
            raise KnowledgeBaseError("faiss-cpu is not installed. Run: pip install -r requirements.txt") from exc
        faiss.write_index(index, str(self.index_path))

    def _read_index(self):
        try:
            import faiss
        except Exception as exc:  # pragma: no cover
            raise KnowledgeBaseError("faiss-cpu is not installed. Run: pip install -r requirements.txt") from exc
        return faiss.read_index(str(self.index_path))

    def _save_chunks(self, chunks: list[KBChunk]) -> None:
        self.docstore_path.write_text(json.dumps([asdict(chunk) for chunk in chunks], ensure_ascii=False, indent=2), encoding="utf-8")

    def _load_chunks(self) -> list[KBChunk]:
        if not self.docstore_path.exists():
            return []
        raw = json.loads(self.docstore_path.read_text(encoding="utf-8"))
        return [KBChunk(**item) for item in raw]

    def _save_manifest(self, manifest: dict[str, Any]) -> None:
        self.manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    def _load_manifest(self) -> dict[str, Any]:
        if not self.manifest_path.exists():
            return {}
        try:
            return json.loads(self.manifest_path.read_text(encoding="utf-8"))
        except Exception:
            return {}
