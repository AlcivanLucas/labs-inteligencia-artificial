"""
LAB09 – Pipeline RAG Avançado: HNSW + HyDE + Cross-Encoder
100% local — sem API Key (TinyLlama 1.1B + SentenceTransformers)

Execução:
    python pipeline.py
    # ou no Colab: !python pipeline.py

Dependências:
    pip install faiss-cpu sentence-transformers transformers accelerate torch numpy tqdm
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import faiss
import torch
from sentence_transformers import SentenceTransformer, CrossEncoder
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline as hf_pipeline
from tqdm import tqdm


# ── Configuração ──────────────────────────────────────────────────────────────

EMB_MODEL_ID  = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
EMBEDDING_DIM = 384

LLM_MODEL_ID  = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

HNSW_M               = 16
HNSW_EF_CONSTRUCTION = 200
HNSW_EF_SEARCH       = 50

CROSS_ENCODER_MODEL = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"  # multilingual PT-BR

CORPUS_PATH = Path(__file__).parent / "corpus_medico.json"

# Few-shot no user message: mostra o padrão exato ao TinyLlama antes de pedir a geração.
# O modelo deve completar após "Trecho do manual:" — approach mais eficaz para modelos 1B.
HYDE_FEW_SHOT_TEMPLATE = """\
Veja o exemplo e replique o padrão para a nova queixa.

EXEMPLO:
Queixa: "dor no peito ao fazer esforço"
Trecho do manual: A angina pectoris estável caracteriza-se por desconforto precordial opressivo, desencadeado pelo esforço físico e aliviado com repouso ou nitrato sublingual. Resulta de isquemia miocárdica transitória por estenose coronariana aterosclerótica ≥70%. O diagnóstico é confirmado por teste ergométrico e cinecoronariografia.

NOVA QUEIXA:
Queixa: "{query}"
Trecho do manual:"""


# ── Corpus ────────────────────────────────────────────────────────────────────

def carregar_corpus(path: Path = CORPUS_PATH) -> tuple[list[str], list[str]]:
    with open(path, encoding="utf-8") as f:
        dados = json.load(f)
    return [d["titulo"] for d in dados], [d["texto"] for d in dados]


# ── Modelos ───────────────────────────────────────────────────────────────────

def carregar_modelos(device: str):
    print(f"Dispositivo: {device.upper()}")

    print(f"\nCarregando embedding model: {EMB_MODEL_ID} ...")
    emb_model = SentenceTransformer(EMB_MODEL_ID, device=device)
    print("✓ Embedding model pronto")

    print(f"\nCarregando LLM: {LLM_MODEL_ID} ...")
    print("  (download ~2.2 GB na primeira execução)")
    tokenizer = AutoTokenizer.from_pretrained(LLM_MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        LLM_MODEL_ID,
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
        device_map="auto",
    )
    pipe = hf_pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        device_map="auto",
    )
    print("✓ LLM pronto")

    print("\nCarregando Cross-Encoder ...")
    ce = CrossEncoder(CROSS_ENCODER_MODEL)
    print("✓ Cross-Encoder pronto\n")

    return emb_model, tokenizer, pipe, ce


# ── Índice HNSW ───────────────────────────────────────────────────────────────

def construir_indice(emb_model: SentenceTransformer, fragmentos: list[str]) -> faiss.IndexHNSWFlat:
    """
    Hiperparâmetros HNSW (análise completa no README):
      M               – conexões por nó (↑RAM, ↑recall)
      ef_construction – qualidade do grafo na construção (sem custo de RAM)
      ef_search       – recall × latência na busca
    """
    print("Gerando embeddings do corpus...")
    embs = emb_model.encode(
        fragmentos, normalize_embeddings=True,
        show_progress_bar=True, convert_to_numpy=True,
    ).astype(np.float32)

    index = faiss.IndexHNSWFlat(EMBEDDING_DIM, HNSW_M)
    index.hnsw.efConstruction = HNSW_EF_CONSTRUCTION
    index.hnsw.efSearch       = HNSW_EF_SEARCH
    index.add(embs)
    print(f"✓ Índice HNSW: {index.ntotal} vetores | M={HNSW_M}")
    return index


# ── HyDE ──────────────────────────────────────────────────────────────────────

def gerar_documento_hipotetico(
    query_coloquial: str,
    tokenizer: AutoTokenizer,
    pipe: hf_pipeline,
) -> str:
    """
    HyDE via TinyLlama 1.1B com prompt few-shot.
    O few-shot no user message ancora o modelo no padrão esperado antes de gerar.
    """
    messages = [
        {"role": "system", "content": "Você é um redator de manuais médicos clínicos."},
        {"role": "user",   "content": HYDE_FEW_SHOT_TEMPLATE.format(query=query_coloquial)},
    ]
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    saida = pipe(
        prompt,
        max_new_tokens=150,   # mais curto = menos desvio do tema
        temperature=0.4,      # menos criativo = mais técnico e focado
        do_sample=True,
        return_full_text=False,
        pad_token_id=tokenizer.eos_token_id,
    )
    texto = saida[0]["generated_text"].strip()
    # Corta na primeira linha em branco para evitar continuações longas
    return texto.split("\n\n")[0].strip()


# ── Retrieval ─────────────────────────────────────────────────────────────────

def buscar_top_k(
    index: faiss.IndexHNSWFlat,
    emb_model: SentenceTransformer,
    texto: str,
    k: int = 10,
) -> tuple[np.ndarray, np.ndarray]:
    """Vetores normalizados → distância L2 equivale à similaridade de cosseno."""
    vec = emb_model.encode(texto, normalize_embeddings=True).reshape(1, -1)
    return index.search(vec, k)


# ── Re-ranking ────────────────────────────────────────────────────────────────

def reranquear(
    ce: CrossEncoder,
    query: str,
    documentos: list[str],
    top_k: int = 3,
) -> list[tuple[float, str]]:
    scores = ce.predict([[query, d] for d in documentos])
    return sorted(zip(scores, documentos), key=lambda x: x[0], reverse=True)[:top_k]


# ── Pipeline ──────────────────────────────────────────────────────────────────

class PipelineRAG:
    def __init__(self):
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.titulos, self.fragmentos = carregar_corpus()
        self.emb_model, self.tokenizer, self.llm_pipe, self.ce = carregar_modelos(device)
        self.index = construir_indice(self.emb_model, self.fragmentos)

    def query(self, query_usuario: str, k_retrieval: int = 10, k_final: int = 3) -> dict:
        sep = "=" * 70
        print(f"\n{sep}\nQUERY : {query_usuario}\n{sep}")

        # Passo 2 – HyDE
        print("\n[Passo 2] HyDE – TinyLlama gerando documento técnico...")
        doc_hipo = gerar_documento_hipotetico(query_usuario, self.tokenizer, self.llm_pipe)
        print(f"\nDocumento Hipotético:\n{doc_hipo}")

        # Passo 3 – Retrieval
        print(f"\n[Passo 3] Top-{k_retrieval} via Bi-Encoder + HNSW...")
        dists, idxs = buscar_top_k(self.index, self.emb_model, doc_hipo, k=k_retrieval)
        dists, idxs = dists[0], idxs[0]

        candidatos = []
        print(f"\n--- TOP-{k_retrieval} (Funil Largo) ---")
        for rank, (d, i) in enumerate(zip(dists, idxs), 1):
            if i == -1:
                continue
            doc, tit = self.fragmentos[i], self.titulos[i]
            candidatos.append(doc)
            print(f"  {rank:02d}. [{tit}]  dist={d:.4f}")

        # Passo 4 – Re-ranking
        print(f"\n[Passo 4] Re-ranking Cross-Encoder → Top-{k_final}...")
        top_k_docs = reranquear(self.ce, query_usuario, candidatos, top_k=k_final)

        print(f"\n--- TOP-{k_final} Finais ---")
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
    pipeline = PipelineRAG()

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
