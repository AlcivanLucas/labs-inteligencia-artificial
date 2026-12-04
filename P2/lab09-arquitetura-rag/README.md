# LAB09 – Arquitetura RAG Avançada (HNSW + HyDE + Cross-Encoders)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1kWKY2FM2rAM13x7HbNkPFCbBkFmsABWl?usp=sharing)

> **Disciplina:** P209 – Arquitetura de Sistemas de IA


---

## Visão Geral

Este laboratório implementa um pipeline de **Retrieval-Augmented Generation (RAG)** de nível de produção para busca em manuais médicos.

O problema central: um paciente usa linguagem coloquial ("*dor de cabeça latejante e luz incomodando*"), mas o manual usa jargão técnico ("*cefaleia pulsátil e fotofobia*"). A similaridade de cosseno pura falha porque os dois textos habitam regiões diferentes do espaço vetorial.

### Solução — Funil de Precisão em 3 Estágios

```
Query Coloquial (paciente)
        │
        ▼
[Passo 2] HyDE – LLM gera Documento Hipotético técnico
        │           (âncora semântica no espaço dos manuais)
        ▼
[Passo 3] Bi-Encoder + Índice HNSW → Top-10 candidatos (funil largo)
        │
        ▼
[Passo 4] Cross-Encoder → Top-3 documentos re-ranqueados (funil estreito)
        │
        ▼
 Contexto injetado no LLM gerador → Resposta fundamentada
```

---

## Passo 1 — Análise dos Hiperparâmetros HNSW vs KNN Exato

### O que é HNSW?

**HNSW (Hierarchical Navigable Small World)** é um grafo hierárquico multicamada para busca aproximada de vizinhos mais próximos (ANN). Cada nó no grafo representa um vetor; as arestas conectam vizinhos próximos. A busca navega do topo (camada esparsa, longo alcance) até a base (camada densa, curto alcance), convergindo para os vizinhos mais próximos em tempo logarítmico.

### Hiperparâmetros e Consumo de RAM

#### `M` — Número de conexões por nó (por camada)

| Valor de M | Comportamento |
|-----------|---------------|
| Baixo (4–8) | Menos RAM, grafo esparso, recall menor |
| Médio (16–32) | Equilíbrio recall/RAM — valor padrão |
| Alto (64+) | Mais RAM, grafo denso, recall alto, busca lenta |

**Fórmula de RAM para os links do grafo:**

```
RAM_links ≈ n_vetores × M × 2 × sizeof(int32)
          = n × M × 8 bytes
```

Para 1 milhão de vetores e M=16: **≈ 128 MB** apenas para os ponteiros do grafo.

#### `ef_construction` — Beam width durante a construção

- Controla quantos candidatos são considerados ao inserir cada nó no grafo.
- **Maior ef_construction → grafo de maior qualidade → maior recall na busca.**
- **Não afeta o tamanho do índice em disco ou RAM** — apenas o tempo de construção.
- Regra prática: `ef_construction ≥ 2 × M`.

### Comparação HNSW vs KNN Exato

| Métrica | KNN Exato | HNSW (M=16, ef_c=200) |
|---------|-----------|----------------------|
| **RAM (vetores)** | O(n × d × 4 bytes) | O(n × d × 4 bytes) |
| **RAM (estrutura)** | Nenhuma | +O(n × M × 8 bytes) ≈ +5–10% |
| **Tempo de busca** | O(n × d) — linear | O(log n × M × d) — logarítmico |
| **Recall** | 100% | ~95–99% configurável |
| **Escalonabilidade** | Não (segundos em 1M vecs) | Sim (milissegundos em 1M vecs) |
| **Construção** | Imediata | Minutos (amortizado) |

**Conclusão prática:** Para o corpus médico de 23 fragmentos deste laboratório, KNN e HNSW têm desempenho equivalente. Em produção com milhões de vetores, HNSW paga um overhead de RAM de ~5–10% (pelos links do grafo) em troca de buscas **mil vezes mais rápidas** que KNN exato. `M` é o knob de RAM; `ef_construction` é o knob de qualidade de construção (sem custo de RAM em produção).

---

## Estrutura do Projeto

```
LAB_P209_ARQUITETURA_RAG/
├── LAB09_RAG_Avancado.ipynb   # Notebook principal (Google Colab)
├── pipeline.py                # Script standalone (execução local)
├── corpus_medico.json         # 23 fragmentos de manuais médicos simulados
├── requirements.txt           # Dependências Python
└── README.md                  # Este arquivo
```

---

## Como Executar

### Google Colab (recomendado)

1. Abra `LAB09_RAG_Avancado.ipynb` no Google Colab.
2. Vá em **Secrets** (ícone de chave) e adicione `OPENAI_API_KEY` com sua chave.
3. Execute todas as células em ordem (`Runtime → Run all`).

### Execução Local

```bash
# 1. Clone o repositório
git clone https://github.com/AlcivanLucas/LAB_P209_ARQUITETURA_RAG.git
cd LAB_P209_ARQUITETURA_RAG

# 2. Instale as dependências
pip install -r requirements.txt

# 3. Configure a API Key
export OPENAI_API_KEY="sk-..."

# 4. Execute o pipeline
python pipeline.py
```

---

## Saída Esperada

Para a query `"dor de cabeça latejante e luz incomodando"`:

**Documento Hipotético (HyDE):** o LLM gera um parágrafo técnico sobre "cefaleia pulsátil unilateral com fotofobia e fonofobia associadas".

**Top-10 (funil largo):** recupera fragmentos sobre Enxaqueca, Fotofobia, Cefaleia Tensional, AVC, Epilepsia, etc.

**Top-3 (funil estreito, após Cross-Encoder):** filtra para Enxaqueca, Fotofobia e Cefaleia Tensional — os mais relevantes clinicamente.

---

## Declaração de Uso de IA


Os fragmentos do corpus médico foram gerados com auxílio de IA generativa e revisados para garantir precisão terminológica, como eu não tenho muito dominio sobre o linguajar desse dominio usei o gemini para me ajudar. A arquitetura do pipeline, os comentários analíticos e a estrutura do código foram elaborados com entendimento crítico de cada componente.
