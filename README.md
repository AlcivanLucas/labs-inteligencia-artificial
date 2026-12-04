# 🧠 Laboratórios de Inteligência Artificial — iCEV

Repositório que reúne **todos os laboratórios práticos da disciplina de Inteligência Artificial** do Instituto iCEV (Prof. Dimmy), desenvolvidos por **Alcivan Lucas** ao longo de 2026.

A série percorre o caminho completo de um LLM moderno: começa implementando o **mecanismo de atenção do zero com NumPy**, monta o **Transformer completo**, treina-o de ponta a ponta e, na segunda etapa, passa para técnicas usadas em produção — **tokenização, fine-tuning com LoRA/QLoRA, alinhamento com DPO, RAG avançado e otimização de inferência na GPU**.

> Antes ficava um repositório por laboratório. Aqui eles foram unificados **preservando o histórico de commits de cada lab** (veja `git log -- P1/lab02-transformer-encoder`, por exemplo).

---

## 📚 Índice dos laboratórios

### P1 — Transformer do zero

| # | Laboratório | O que foi feito | Stack | Colab |
|---|---|---|---|---|
| 01 | [Scaled Dot-Product Attention](P1/lab01-scaled-dot-product-attention) | Softmax e atenção `softmax(QKᵀ/√dₖ)·V` com testes de dimensão e precisão | NumPy | [▶](https://colab.research.google.com/drive/1ZUmrk1zRhYS-wVC2cfUyhzuk93wQPM9P?usp=sharing) |
| 02 | [Transformer Encoder](P1/lab02-transformer-encoder) | Embeddings, Multi-Head Attention, FFN, Add & Norm e pilha de N=6 camadas | NumPy, Pandas | [▶](https://colab.research.google.com/drive/1ckGcLo-yYV0cG1hFAJsQpCdifgHvr8dw?usp=sharing) |
| 03 | [Transformer Decoder](P1/lab03-transformer-decoder) | Máscara causal (look-ahead), Cross-Attention e loop de inferência auto-regressivo | NumPy | [▶](https://colab.research.google.com/drive/1x2XmDdA9heAaVkTkFmEiPzZlY1jUIMJY?usp=sharing) |
| 04 | [Transformer Completo](P1/lab04-full-transformer) | Integração Encoder-Decoder e inferência fim-a-fim com "Thinking Machines" | NumPy | [▶](https://colab.research.google.com/drive/1KkN6P3vw2fkFbteYiJaDadT1GnIVabYd?usp=sharing) |
| 05 | [Treinamento do Transformer](P1/lab05-treinamento-transformer) | Loop de treino real (EN→DE, Multi30k), backprop, Adam e teste de overfitting | PyTorch, 🤗 Transformers | [▶](https://colab.research.google.com/drive/1OdNUs43fg8OAmIo50ke9xrWjbHH86jKZ?usp=sharing) |

### P2 — LLMs na prática

| # | Laboratório | O que foi feito | Stack | Colab |
|---|---|---|---|---|
| 06 | [Tokenizador BPE e WordPiece](P2/lab06-tokenizador-bpe) | BPE implementado do zero e análise das sub-palavras `##` do WordPiece (BERT) | Python, 🤗 Transformers | — |
| 07 | [Fine-tuning com LoRA e QLoRA](P2/lab07-fine-tuning-lora-qlora) | Dataset sintético de suporte de TI + fine-tuning do TinyLlama-1.1B em 4-bit | PEFT, TRL, bitsandbytes | [▶](https://colab.research.google.com/drive/1OoxoLCTVl7_aAL64UYUSgDHHi0B1WUOV?usp=sharing) |
| 08 | [Alinhamento com DPO](P2/lab08-alinhamento-dpo) | Alinhamento HHH (Helpful, Honest, Harmless) com Direct Preference Optimization | TRL (DPO), PEFT | [▶](https://colab.research.google.com/drive/1Mn1aon_26aiYCUFcyuHv9onx1--MMdrj?usp=sharing) |
| 09 | [Arquitetura RAG Avançada](P2/lab09-arquitetura-rag) | Funil HyDE → Bi-Encoder + HNSW → Cross-Encoder sobre um corpus médico | FAISS, Sentence-Transformers | [▶](https://colab.research.google.com/drive/1kWKY2FM2rAM13x7HbNkPFCbBkFmsABWl?usp=sharing) |
| 10 | [Pipeline Definitivo: RAG + QLoRA](P2/lab10-pipeline-rag-qlora) | Contexto longo com QLoRA 4-bit + KV Cache + SDPA/FlashAttention-2 (42× mais rápido) | PyTorch, bitsandbytes | [▶](https://colab.research.google.com/drive/14xRcu1i6OV_XEozTI0sxPIZrn_nGOS4q?usp=sharing) |

---

## 🗺️ Trilha de aprendizado

```
P1 · Transformer do zero (NumPy)                 P2 · LLMs na prática (PyTorch / Hugging Face)
──────────────────────────────────               ─────────────────────────────────────────────
01 Atenção ─► 02 Encoder ─► 03 Decoder            06 Tokenização (BPE / WordPiece)
                 │              │                         │
                 └──► 04 Transformer completo             ▼
                              │                    07 Fine-tuning (LoRA / QLoRA)
                              ▼                           │
                  05 Treinamento fim-a-fim                ▼
                                                   08 Alinhamento (DPO)
                                                          │
                                                          ▼
                                                   09 RAG avançado (HyDE + HNSW + Re-rank)
                                                          │
                                                          ▼
                                                   10 Pipeline final (RAG + QLoRA + KV Cache)
```

---

## 📁 Estrutura do repositório

```
.
├── P1/                                   # 1ª etapa — Transformer do zero
│   ├── lab01-scaled-dot-product-attention/
│   ├── lab02-transformer-encoder/
│   ├── lab03-transformer-decoder/
│   ├── lab04-full-transformer/
│   └── lab05-treinamento-transformer/
├── P2/                                   # 2ª etapa — LLMs na prática
│   ├── lab06-tokenizador-bpe/
│   ├── lab07-fine-tuning-lora-qlora/
│   ├── lab08-alinhamento-dpo/
│   ├── lab09-arquitetura-rag/
│   └── lab10-pipeline-rag-qlora/
├── .gitignore
└── README.md                             # este arquivo
```

Cada laboratório é **independente** e tem o próprio `README.md` com objetivo, explicação técnica, instruções de execução, resultados e declaração de uso de IA generativa.

---

## ▶️ Como executar

O jeito mais simples é usar o link do **Google Colab** de cada lab (os labs 07 a 10 precisam de GPU — use a T4 gratuita).

Para rodar localmente, entre na pasta do lab e use um ambiente virtual próprio:

```bash
git clone https://github.com/AlcivanLucas/labs-inteligencia-artificial.git
cd labs-inteligencia-artificial/P2/lab09-arquitetura-rag

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt    # labs 01–04 e 06 só precisam de: pip install numpy pandas transformers
```

Depois siga a seção "Como executar" do README do lab.

| Lab | Requisitos mínimos |
|---|---|
| 01–04 | Python 3.10+ e NumPy (CPU) |
| 05 | PyTorch — roda em CPU, mas é lento |
| 06 | `transformers` (CPU) |
| 07–10 | GPU NVIDIA (T4 do Colab é suficiente); lab 08 pede um `HF_TOKEN` em `.env` (veja `.env.example`) |

> ⚠️ Não versione ambientes virtuais (`.venv/`), checkpoints de modelos nem arquivos `.env` — o `.gitignore` da raiz já cobre isso.

---

## 🤖 Uso de IA generativa

Conforme exigido pelos roteiros, cada laboratório declara no próprio README em que partes houve apoio de IA generativa (Gemini, Manus etc.). Todo o conteúdo foi revisado e validado pelo aluno.

---

## 📝 Observações sobre a unificação

- Os repositórios originais `LAB_P102` … `LAB_P210` e `Scaled-Dot-Product-Attention` foram importados com `git filter-repo`, mantendo todos os commits.
- A pasta `.venv/` que havia sido versionada por engano no Lab 03 (~105 MB) foi removida do histórico.
- No repositório original do Lab 04, o último commit tinha substituído o README do Transformer completo por uma versão do Lab 07. Aqui o README original do Lab 04 foi restaurado e aqueles arquivos foram movidos para [`P2/lab07-fine-tuning-lora-qlora/versao-inicial/`](P2/lab07-fine-tuning-lora-qlora/versao-inicial).
- O enunciado do Lab 10 foi renomeado para `ENUNCIADO.md`.

---

**Alcivan Lucas** · Instituto iCEV · Teresina-PI
