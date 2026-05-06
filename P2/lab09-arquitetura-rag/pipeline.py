"""
LAB09 – Pipeline RAG Avançado: HNSW + HyDE + Cross-Encoder
Versão standalone (execução local ou Google Colab via !python pipeline.py)

Dependências:
    pip install openai faiss-cpu sentence-transformers numpy tqdm
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import faiss
from openai import OpenAI
from sentence_transformers import CrossEncoder
from tqdm import tqdm


# ── Configuração ──────────────────────────────────────────────────────────────

EMBEDDING_MODEL = "text-embedding-3-small"
EMBEDDING_DIM   = 1536
LLM_MODEL       = "gpt-4o-mini"

HNSW_M               = 16
HNSW_EF_CONSTRUCTION = 200
HNSW_EF_SEARCH       = 50

CROSS_ENCODER_MODEL  = "cross-encoder/ms-marco-MiniLM-L-6-v2"

CORPUS_PATH = Path(__file__).parent / "corpus_medico.json"


# ── Carregamento do corpus ────────────────────────────────────────────────────

def carregar_corpus(path: Path = CORPUS_PATH) -> tuple[list[str], list[str]]:
    with open(path, encoding="utf-8") as f:
        dados = json.load(f)
    titulos   = [d["titulo"] for d in dados]
    fragmentos = [d["texto"]  for d in dados]
    return titulos, fragmentos


# ── Embeddings ────────────────────────────────────────────────────────────────

def get_embedding(client: OpenAI, texto: str) -> np.ndarray:
    resp = client.embeddings.create(input=texto, model=EMBEDDING_MODEL)
    return np.array(resp.data[0].embedding, dtype=np.float32)


def gerar_embeddings_corpus(client: OpenAI, fragmentos: list[str]) -> np.ndarray:
    print(f"Gerando embeddings ({len(fragmentos)} fragmentos)...")
    vecs = [get_embedding(client, f) for f in tqdm(fragmentos, desc="Embedding")]
    return np.array(vecs, dtype=np.float32)


# ── Índice HNSW ───────────────────────────────────────────────────────────────

def construir_indice_hnsw(embeddings: np.ndarray) -> faiss.IndexHNSWFlat:
    """
    Constrói um índice HNSW com FAISS.

    Hiperparâmetros (ver README para análise completa):
      M               – conexões por nó (afeta RAM e recall)
      ef_construction – beam width na construção (afeta qualidade do grafo)
      ef_search       – beam width na busca (afeta recall × velocidade)
    """
    index = faiss.IndexHNSWFlat(EMBEDDING_DIM, HNSW_M)
    index.hnsw.efConstruction = HNSW_EF_CONSTRUCTION
    index.hnsw.efSearch       = HNSW_EF_SEARCH
    index.add(embeddings)
    print(f"✓ Índice HNSW: {index.ntotal} vetores | M={HNSW_M} | ef_c={HNSW_EF_CONSTRUCTION}")
    return index


# ── HyDE – Hypothetical Document Embedding ───────────────────────────────────

SYSTEM_HYDE = (
    "Você é um médico especialista redator de manuais clínicos. "
    "Gere um trecho técnico de manual médico (3–4 frases) que responderia "
    "à queixa do paciente. Use terminologia clínica precisa e jargão médico."
)


def gerar_documento_hipotetico(client: OpenAI, query_coloquial: str) -> str:
    """
    HyDE: transforma query coloquial em documento hipotético técnico.
    O LLM 'alucina' um trecho de manual que responderia à query.
    Esse documento falso serve como âncora vetorial no espaço dos manuais.
    """
    resp = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_HYDE},
            {"role": "user",   "content": f'Queixa do paciente: "{query_coloquial}"'},
        ],
        temperature=0.7,
        max_tokens=300,
    )
    return resp.choices[0].message.content.strip()


# ── Retrieval (Bi-Encoder + HNSW) ────────────────────────────────────────────

def buscar_top_k(
    index: faiss.IndexHNSWFlat,
    vetor_query: np.ndarray,
    k: int = 10,
) -> tuple[np.ndarray, np.ndarray]:
    """Busca os k vizinhos mais próximos. Normaliza para equivalência cosine."""
    norm = np.linalg.norm(vetor_query) + 1e-10
    vetor_2d = (vetor_query / norm).reshape(1, -1)
    distancias, indices = index.search(vetor_2d, k)
    return distancias[0], indices[0]


# ── Re-ranking (Cross-Encoder) ────────────────────────────────────────────────

def reranquear(
    cross_encoder: CrossEncoder,
    query_original: str,
    documentos: list[str],
    top_k: int = 3,
) -> list[tuple[float, str]]:
    """Re-rankeia documentos com Cross-Encoder e retorna os top_k."""
    pares  = [[query_original, doc] for doc in documentos]
    scores = cross_encoder.predict(pares)
    ranked = sorted(zip(scores, documentos), key=lambda x: x[0], reverse=True)
    return ranked[:top_k]


# ── Pipeline Completo ─────────────────────────────────────────────────────────

class PipelineRAG:
    def __init__(self, openai_api_key: str):
        self.client       = OpenAI(api_key=openai_api_key)
        self.titulos, self.fragmentos = carregar_corpus()
        embeddings        = gerar_embeddings_corpus(self.client, self.fragmentos)
        self.index        = construir_indice_hnsw(embeddings)
        print("Carregando Cross-Encoder...")
        self.cross_encoder = CrossEncoder(CROSS_ENCODER_MODEL)
        print("✓ Pipeline RAG pronto!\n")

    def query(
        self,
        query_usuario: str,
        k_retrieval: int = 10,
        k_final: int = 3,
        verbose: bool = True,
    ) -> dict:
        sep = "=" * 70

        if verbose:
            print(f"\n{sep}")
            print(f"QUERY : {query_usuario}")
            print(sep)

        # Passo 2: HyDE
        if verbose:
            print("\n[Passo 2] Gerando Documento Hipotético (HyDE)...")
        doc_hipo = gerar_documento_hipotetico(self.client, query_usuario)
        if verbose:
            print(f"\nDocumento Hipotético:\n{doc_hipo}")

        # Vetorizar HyDE
        hyde_vec = get_embedding(self.client, doc_hipo)

        # Passo 3: Retrieval via HNSW
        if verbose:
            print(f"\n[Passo 3] Top-{k_retrieval} via Bi-Encoder + HNSW...")
        dists, idxs = buscar_top_k(self.index, hyde_vec, k=k_retrieval)

        candidatos = []
        if verbose:
            print(f"\n--- TOP-{k_retrieval} Candidatos (Funil Largo) ---")
        for rank, (d, i) in enumerate(zip(dists, idxs), 1):
            if i == -1:
                continue
            doc, tit = self.fragmentos[i], self.titulos[i]
            candidatos.append(doc)
            if verbose:
                print(f"  {rank:02d}. [{tit}] dist={d:.4f}  {doc[:80]}...")

        # Passo 4: Re-ranking
        if verbose:
            print(f"\n[Passo 4] Re-ranking → Top-{k_final}...")
        top_k_docs = reranquear(self.cross_encoder, query_usuario, candidatos, top_k=k_final)

        if verbose:
            print(f"\n--- TOP-{k_final} Finais (contexto para o LLM) ---")
            for rank, (score, doc) in enumerate(top_k_docs, 1):
                idx_t = self.fragmentos.index(doc) if doc in self.fragmentos else -1
                tit   = self.titulos[idx_t] if idx_t >= 0 else "?"
                print(f"\n{'─'*70}")
                print(f"#{rank} [{tit}]  CE score = {score:.4f}")
                print(doc)

        return {
            "query"                : query_usuario,
            "documento_hipotetico" : doc_hipo,
            "top_k_inicial"        : candidatos,
            "top_k_final"          : [(float(s), d) for s, d in top_k_docs],
        }


# ── Ponto de Entrada ──────────────────────────────────────────────────────────

def main():
    api_key = os.environ.get("OPENAI_API_KEY", "")
    if not api_key:
        print("❌ Defina a variável de ambiente OPENAI_API_KEY antes de executar.")
        sys.exit(1)

    pipeline = PipelineRAG(openai_api_key=api_key)

    queries = [
        "dor de cabeça latejante e luz incomodando",
        "meu coração tá batendo muito rápido e sinto falta de ar",
        "to sempre com sono, engordando e com muito frio mesmo no verão",
    ]

    for q in queries:
        pipeline.query(q)
        print()


if __name__ == "__main__":
    main()
