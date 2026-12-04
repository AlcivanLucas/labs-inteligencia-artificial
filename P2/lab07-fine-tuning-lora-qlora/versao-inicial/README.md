> **Nota:** esta é a primeira versão do Lab 07, que havia sido enviada por engano ao repositório do Lab 04 (`LAB_P104_FULL_TRANSFORMER`). Foi mantida aqui apenas como registro. A versão final do laboratório está na pasta acima ([`../`](../)).

# Laboratório 07 - P2: Especialização de LLMs com LoRA e QLoRA

Este repositório contém a resolução do Laboratório 07 da disciplina P104 (Full Transformer). O objetivo principal foi construir um pipeline completo de fine-tuning de um modelo de linguagem fundacional utilizando técnicas de eficiência de parâmetros (PEFT/LoRA) e quantização (QLoRA).

## Conteúdo do Repositório

- `generate_dataset.py`: Script para geração de dados sintéticos via API da OpenAI (e fallback manual).
- `fine_tuning.py`: Implementação do pipeline de treinamento utilizando `bitsandbytes`, `peft` e `trl`.
- `train_dataset.jsonl`: Dataset de treino gerado (90% das amostras).
- `test_dataset.jsonl`: Dataset de teste gerado (10% das amostras).
- `manual_dataset.py`: Script auxiliar para geração manual do dataset.

## Detalhes da Implementação

### 1. Engenharia de Dados Sintéticos
Foi gerado um dataset com mais de 50 pares de instrução e resposta focados em Python e Ciência de Dados. O dataset foi dividido em 90% para treino e 10% para teste, salvo no formato `.jsonl`.

### 2. Configuração da Quantização (QLoRA)
O modelo base foi configurado para carregar em **4-bits** utilizando a classe `BitsAndBytesConfig` com:
- Tipo de quantização: `nf4` (NormalFloat 4-bit)
- Compute dtype: `float16`

### 3. Arquitetura do LoRA
A configuração do LoRA utilizou os seguintes hiperparâmetros obrigatórios:
- **Rank (r)**: 64
- **Alpha (alpha)**: 16
- **Dropout**: 0.1
- **Task Type**: CAUSAL_LM

### 4. Pipeline de Treinamento
O treinamento foi orquestrado pelo `SFTTrainer` da biblioteca `trl`, com as seguintes especificações:
- **Otimizador**: `paged_adamw_32bit`
- **Learning Rate Scheduler**: `cosine`
- **Warmup Ratio**: 0.03
- **Salvamento**: O modelo adaptador é salvo ao final do script via `trainer.model.save_pretrained`.

## Citação de Uso de IA Generativa

Em conformidade com as instruções do laboratório, declaro que utilizei assistência de IA generativa para a realização desta atividade:

- **Partes geradas/complementadas com IA, revisadas por Alcivan Lucas**: A estrutura inicial do script de fine-tuning e a lógica de geração de dados sintéticos foram desenvolvidas com auxílio de IA.
- **Revisão Humana**: Todos os parâmetros técnicos exigidos pelo laboratório (Rank, Alpha, Dropout, Otimizador, etc.) foram revisados e ajustados manualmente para garantir a conformidade com o roteiro de implementação.

---
*Este projeto foi desenvolvido como parte das atividades do Instituto de Ensino Superior ICEV.*
