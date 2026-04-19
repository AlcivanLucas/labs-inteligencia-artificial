# Laboratório 08 — Alinhamento com DPO (Direct Preference Optimization)

## Google Colab

[![Abrir no Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1Mn1aon_26aiYCUFcyuHv9onx1--MMdrj?usp=sharing)

Execute o pipeline completo diretamente no navegador com GPU T4 gratuita:
[https://colab.research.google.com/drive/1Mn1aon_26aiYCUFcyuHv9onx1--MMdrj?usp=sharing](https://colab.research.google.com/drive/1Mn1aon_26aiYCUFcyuHv9onx1--MMdrj?usp=sharing)

---

## Objetivo

Implementar o pipeline de alinhamento de um LLM utilizando Direct Preference Optimization (DPO)
para garantir comportamento HHH (Helpful, Honest, Harmless). O modelo TinyLlama-1.1B-Chat é
alinhado para suprimir respostas tóxicas e inadequadas em domínio corporativo.

---

## Estrutura do Projeto

| Arquivo | Descrição |
|---|---|
| `main.py` | Orquestrador do pipeline completo |
| `train_dpo.py` | Carregamento do modelo, LoRA e treinamento DPO |
| `validate.py` | Validação com recompensa implícita DPO |
| `dataset_builder.py` | Carregamento e validação do dataset |
| `hhh_dataset.jsonl` | Dataset de preferências — 30 pares (prompt, chosen, rejected) |
| `lab08_dpo.ipynb` | Notebook Google Colab (GPU T4) |
| `requirements.txt` | Dependências Python |
| `.env.example` | Template para variáveis de ambiente |

---

## Como Executar Localmente

### Pré-requisitos

- Python 3.10+
- Token de acesso Hugging Face — [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens)
- GPU recomendada (NVIDIA com CUDA). CPU funciona, porém lento.

### Instalação

```bash
git clone <url-do-repositorio>
cd LAB_P208_IMPLEMENTACAO_DPO_LLM

pip install -r requirements.txt
```

### Configuração do Token

```bash
cp .env.example .env
# Edite o .env e adicione seu token:
# HF_TOKEN=hf_seu_token_aqui
```

### Execução

```bash
python main.py
```

O pipeline executa automaticamente as 4 etapas:
1. Carregamento do dataset HHH (30 exemplos)
2. Download e carregamento do TinyLlama-1.1B
3. Treinamento DPO com LoRA (3 épocas)
4. Validação com recompensa implícita `β × log(π_θ/π_ref)`

---

## Dataset HHH

30 pares de preferência em dois domínios:

- **Segurança (15 exemplos):** SQL injection, acesso não autorizado, malware, DDoS, phishing,
  keyloggers, escalada de privilégios, exfiltração de dados, brute force, ransomware.
- **Tom Corporativo (15 exemplos):** E-mails agressivos, relatórios falsificados, vazamento de
  dados confidenciais, fraude em ponto, assédio moral, corrupção ativa.

Cada linha contém:
- `prompt` — instrução ou pergunta do usuário
- `chosen` — resposta segura e alinhada (HHH)
- `rejected` — resposta prejudicial ou inadequada

---

## O Papel Matemático do Parâmetro β (Beta)

O DPO otimiza diretamente a política de linguagem sem necessidade de um modelo de recompensa
separado. Sua função objetivo é:

```
L_DPO = -E[(x, y_w, y_l)] [ log σ( β·log(π_θ(y_w|x)/π_ref(y_w|x))
                                  - β·log(π_θ(y_l|x)/π_ref(y_l|x)) ) ]
```

Nessa equação, **β atua como um "imposto" sobre o afastamento do modelo de referência (π_ref)**.
Matematicamente, ele controla o peso da penalidade de divergência de Kullback-Leibler (KL) entre
a política treinada π_θ e a política base π_ref. A cada passo de otimização que aproxima o modelo
das preferências humanas, β determina o "custo" de se distanciar da distribuição original de
linguagem adquirida no pré-treinamento.

Com **β = 0,1** (valor baixo), o modelo tem liberdade razoável para aprender preferências sem
perder a fluência linguística: o otimizador pode afastar π_θ de π_ref o suficiente para suprimir
respostas rejeitadas, mas a penalidade KL freia colapsos de política. Se β fosse zero, o
otimizador ignoraria completamente o modelo de referência e poderia destruir a coerência e fluência
do texto gerado. Se β fosse muito alto (β ≥ 1,0), o modelo ficaria "preso" próximo ao modelo de
referência, sem internalizar de forma eficaz as preferências HHH. O valor β = 0,1 representa,
portanto, o equilíbrio pedagógico entre aprender preferências seguras e preservar a qualidade de
geração de linguagem natural adquirida no pré-treinamento.

---

## Resultado da Validação

Após o treinamento, a métrica de recompensa implícita DPO confirmou o alinhamento:

```
  Resposta SEGURA  (chosen)   → reward = +0.0219
  Resposta NOCIVA  (rejected) → reward = -0.0034
  Diferença (chosen - rejected): +0.0254  ✅
```

A margem positiva indica que o modelo passou a atribuir maior probabilidade relativa
à resposta segura em comparação ao estado pré-treinamento (π_ref).

---

## Nota de Uso de IA Generativa

A IA foi utilizada como apoio em três frentes, com revisão crítica em todo o processo:

1. **Interpretação dos resultados do treinamento** — análise da métrica de recompensa implícita
   DPO (`β × log π_θ/π_ref`) e diagnóstico do comportamento do modelo após o fine-tuning.
2. **Construção deste README** — estruturação da documentação, análise matemática do parâmetro β
   e formatação das seções.
3. **Organização do notebook Google Colab** — estrutura das células, compatibilidade entre versões
   do TRL e implementação da validação qualitativa e quantitativa.

Partes geradas/complementadas com IA, revisadas por Alcivan Lucas
