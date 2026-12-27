"""Hybrid ground-truth retriever combining FAISS dense embeddings and BM25 sparse search via RRF."""

from __future__ import annotations

import json
import logging
import re
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import faiss
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from backend.config import settings
from backend.schemas import DocumentChunk, RetrievalHit

logger = logging.getLogger(__name__)


def _tokenize(text: str) -> list[str]:
    """Tokenize text into lowercase alphanumeric terms for BM25 lexical scoring."""
    tokens = re.findall(r"\b\w+\b", text.lower())
    return tokens if tokens else [""]


class HybridIndexer:
    """Dual-index ground-truth retriever fusing FAISS dense similarity and BM25 via RRF."""

    def __init__(
        self,
        embedding_model_name: str | None = None,
        rrf_k: int | None = None,
        dense_weight: float | None = None,
        sparse_weight: float | None = None,
        embedder: Any | None = None,
    ) -> None:
        self.embedding_model_name = embedding_model_name or settings.embedding_model
        self.rrf_k = settings.rrf_k if rrf_k is None else rrf_k
        self.dense_weight = settings.dense_weight if dense_weight is None else dense_weight
        self.sparse_weight = settings.sparse_weight if sparse_weight is None else sparse_weight
        self._embedder = embedder
        self._embedder_lock = threading.Lock()

        self.chunks: list[DocumentChunk] = []
        self.faiss_index: faiss.Index | None = None
        self.bm25: BM25Okapi | None = None

    @property
    def embedder(self) -> Any:
        """Lazily load the SentenceTransformer model on first encoding call (thread-safe)."""
        if self._embedder is None:
            with self._embedder_lock:
                if self._embedder is None:
                    logger.info("Loading embedding model: %s", self.embedding_model_name)
                    self._embedder = SentenceTransformer(self.embedding_model_name)
        return self._embedder

    def _encode_texts(self, texts: list[str]) -> np.ndarray:
        """Encode texts into L2-normalized float32 embeddings for cosine similarity via IndexFlatIP."""
        raw = self.embedder.encode(
            texts,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        embeddings = np.asarray(raw, dtype=np.float32)
        if embeddings.ndim == 1:
            embeddings = embeddings.reshape(1, -1)
        faiss.normalize_L2(embeddings)
        return embeddings

    def build_index(self, chunks: list[DocumentChunk]) -> HybridIndexer:
        """Index a list of `DocumentChunk` items into FAISS (dense) and BM25Okapi (sparse)."""
        if not chunks:
            raise ValueError("Cannot build HybridIndexer with an empty chunk list.")

        self.chunks = list(chunks)
        texts = [chunk.text for chunk in self.chunks]

        embeddings = self._encode_texts(texts)
        dimension = embeddings.shape[1]
        index = faiss.IndexFlatIP(dimension)
        index.add(embeddings)
        self.faiss_index = index

        tokenized_corpus = [_tokenize(text) for text in texts]
        self.bm25 = BM25Okapi(tokenized_corpus)
        return self

    def retrieve_with_scores(
        self,
        query: str,
        top_k: int = 5,
        dense_weight: float | None = None,
        sparse_weight: float | None = None,
    ) -> list[RetrievalHit]:
        """Retrieve top-k chunks using Reciprocal Rank Fusion (RRF) with detailed score telemetry."""
        if top_k < 1:
            raise ValueError("top_k must be >= 1.")
        if self.faiss_index is None or self.bm25 is None or not self.chunks:
            raise RuntimeError("Index is empty. Call `build_index()` or `load_index()` first.")
        if not query or not query.strip():
            return []

        num_chunks = len(self.chunks)
        candidate_k = min(num_chunks, max(top_k * 4, 20))

        # 1. Dense ranking via FAISS cosine similarity
        query_vec = self._encode_texts([query])
        dense_raw_scores, dense_raw_indices = self.faiss_index.search(query_vec, candidate_k)

        dense_ranks: dict[int, int] = {}
        dense_scores: dict[int, float] = {}
        for rank_idx, (doc_idx, score) in enumerate(
            zip(dense_raw_indices[0].tolist(), dense_raw_scores[0].tolist()), start=1
        ):
            if doc_idx < 0:
                continue
            dense_ranks[doc_idx] = rank_idx
            dense_scores[doc_idx] = float(score)

        # 2. Sparse ranking via BM25Okapi (only rank chunks with positive lexical match)
        query_tokens = _tokenize(query)
        bm25_all_scores = self.bm25.get_scores(query_tokens)
        sorted_sparse_indices = np.argsort(-bm25_all_scores)[:candidate_k].tolist()

        sparse_ranks: dict[int, int] = {}
        sparse_scores: dict[int, float] = {}
        sparse_rank = 1
        for doc_idx in sorted_sparse_indices:
            score = float(bm25_all_scores[doc_idx])
            if score <= 0.0:
                continue
            sparse_ranks[doc_idx] = sparse_rank
            sparse_scores[doc_idx] = score
            sparse_rank += 1

        # 3. Reciprocal Rank Fusion (RRF): sum(weight / (k + rank))
        d_weight = self.dense_weight if dense_weight is None else dense_weight
        s_weight = self.sparse_weight if sparse_weight is None else sparse_weight
        candidate_ids = set(dense_ranks.keys()) | set(sparse_ranks.keys())
        fused: list[tuple[float, float, float, int]] = []
        for doc_idx in candidate_ids:
            rrf_score = 0.0
            if doc_idx in dense_ranks:
                rrf_score += d_weight / (self.rrf_k + dense_ranks[doc_idx])
            if doc_idx in sparse_ranks:
                rrf_score += s_weight / (self.rrf_k + sparse_ranks[doc_idx])
            fused.append(
                (
                    rrf_score,
                    dense_scores.get(doc_idx, 0.0),
                    sparse_scores.get(doc_idx, 0.0),
                    doc_idx,
                )
            )

        fused.sort(key=lambda item: (-item[0], -item[1], -item[2], item[3]))

        hits: list[RetrievalHit] = []
        for rank, (rrf_score, d_score, s_score, doc_idx) in enumerate(fused[:top_k], start=1):
            hits.append(
                RetrievalHit(
                    chunk=self.chunks[doc_idx],
                    dense_score=d_score,
                    sparse_score=s_score,
                    rrf_score=rrf_score,
                    rank=rank,
                )
            )
        return hits

    def retrieve(self, query: str, top_k: int = 5) -> list[DocumentChunk]:
        """Merge dense FAISS and sparse BM25 rankings via RRF (k=60) and return top-k chunks."""
        return [hit.chunk for hit in self.retrieve_with_scores(query, top_k=top_k)]

    def _resolve_index_dir(self, corpus_id: str, directory: str | Path | None) -> Path:
        if directory is not None:
            return Path(directory).resolve()
        settings.ensure_directories()
        return (settings.corpus_dir / corpus_id).resolve()

    def save_index(
        self,
        corpus_id: str = "default",
        directory: str | Path | None = None,
    ) -> Path:
        """Persist FAISS index, chunk payloads, and metadata under `data/corpus/<corpus_id>`."""
        if self.faiss_index is None or not self.chunks:
            raise RuntimeError("Cannot save an empty index. Call `build_index()` first.")

        target_dir = self._resolve_index_dir(corpus_id=corpus_id, directory=directory)
        target_dir.mkdir(parents=True, exist_ok=True)

        faiss.write_index(self.faiss_index, str(target_dir / "faiss.index"))

        chunks_payload = [chunk.model_dump(mode="json") for chunk in self.chunks]
        (target_dir / "chunks.json").write_text(
            json.dumps(chunks_payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        metadata = {
            "corpus_id": corpus_id,
            "embedding_model_name": self.embedding_model_name,
            "rrf_k": self.rrf_k,
            "dense_weight": self.dense_weight,
            "sparse_weight": self.sparse_weight,
            "num_chunks": len(self.chunks),
            "saved_at": datetime.now(timezone.utc).isoformat(),
        }
        (target_dir / "metadata.json").write_text(
            json.dumps(metadata, indent=2),
            encoding="utf-8",
        )
        return target_dir

    def load_index(
        self,
        corpus_id: str = "default",
        directory: str | Path | None = None,
    ) -> HybridIndexer:
        """Load a persisted FAISS + BM25 corpus index from `data/corpus/<corpus_id>`."""
        target_dir = self._resolve_index_dir(corpus_id=corpus_id, directory=directory)
        faiss_path = target_dir / "faiss.index"
        chunks_path = target_dir / "chunks.json"
        meta_path = target_dir / "metadata.json"

        if not faiss_path.exists() or not chunks_path.exists():
            raise FileNotFoundError(f"Persisted index files not found in: {target_dir}")

        if meta_path.exists():
            metadata = json.loads(meta_path.read_text(encoding="utf-8"))
            self.embedding_model_name = metadata.get(
                "embedding_model_name", self.embedding_model_name
            )
            self.rrf_k = int(metadata.get("rrf_k", self.rrf_k))
            self.dense_weight = float(metadata.get("dense_weight", self.dense_weight))
            self.sparse_weight = float(metadata.get("sparse_weight", self.sparse_weight))

        raw_chunks = json.loads(chunks_path.read_text(encoding="utf-8"))
        self.chunks = [DocumentChunk.model_validate(item) for item in raw_chunks]
        self.faiss_index = faiss.read_index(str(faiss_path))
        self.bm25 = BM25Okapi([_tokenize(chunk.text) for chunk in self.chunks])
        return self

    @classmethod
    def from_disk(
        cls,
        corpus_id: str = "default",
        directory: str | Path | None = None,
        embedder: Any | None = None,
    ) -> HybridIndexer:
        """Instantiate and load a persisted `HybridIndexer` from disk."""
        instance = cls(embedder=embedder)
        return instance.load_index(corpus_id=corpus_id, directory=directory)
