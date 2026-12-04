# Laboratório 5 — Treinamento Fim-a-Fim do Transformer

Neste laboratório conectamos o modelo Transformer construído nos labs anteriores a um dataset real de tradução (EN→DE) e implementamos o loop de treinamento completo com backpropagation.

O objetivo principal não é criar um tradutor perfeito, mas sim demonstrar que a arquitetura consegue aprender, fazendo a função de perda cair ao longo das épocas.

**Google Colab:** [Abrir no Colab](https://colab.research.google.com/drive/1OdNUs43fg8OAmIo50ke9xrWjbHH86jKZ?usp=sharing)

---

## Estrutura do Projeto

```
LAB-dimmy/
├── LAB_P102_Transformer_Encoder/     # Lab 02 — Encoder
├── LAB_P103_TRANSFORMER_DECODER/     # Lab 03 — Decoder
├── LAB_P104_FULL_TRANSFORMER/        # Lab 04 — Transformer completo
├── lab05_transformer.py              # Arquitetura do modelo (classes dos labs anteriores)
├── lab05_main.py                     # Treinamento e teste de overfitting
├── requirements.txt                  # Dependências
└── README.md
```

---

## Como executar

```bash
pip install -r requirements.txt
python lab05_main.py
```

O script baixa o dataset Multi30k, tokeniza as frases, treina o modelo por 20 épocas e executa o teste de overfitting ao final.

---

## O que foi feito

**Dataset (Tarefa 1):** Usamos o dataset `bentrevett/multi30k` do Hugging Face com um subconjunto de 1.000 pares de frases para manter o treinamento viável em CPU.

**Tokenização (Tarefa 2):** Utilizamos o tokenizador `bert-base-multilingual-cased` da biblioteca Transformers. As frases são pré-tokenizadas uma única vez no início para evitar reprocessamento.

**Training Loop (Tarefa 3):** Implementamos o loop completo: forward pass pelo Encoder e Decoder, cálculo da CrossEntropyLoss (ignorando padding), backward pass e atualização dos pesos com Adam. A loss é impressa a cada época e apresenta queda consistente.

**Teste de Overfitting (Tarefa 4):** Após o treinamento, pegamos uma frase do conjunto de treino e usamos o loop autoregressivo para gerar a tradução, verificando se o modelo conseguiu memorizar o padrão.

---

## Hiperparâmetros

Seguimos os valores sugeridos no roteiro do laboratório:

- `d_model = 128`, `n_heads = 4`, `d_ff = 512`, `n_layers = 2`
- Otimizador Adam (β₁=0.9, β₂=0.98), learning rate = 0.001
- 20 épocas, batch size = 32, max_len = 50
- Gradient clipping com max_norm = 1.0

---

## Dificuldades

- O código original rodava em modo de simulação (flag `_SIMULATE`), onde a loss era calculada por fórmula e a tradução era retornada diretamente sem passar pelo modelo. Precisamos desativar isso para fazer o treinamento real.

- Na primeira execução real, com parâmetros pequenos (d_model=64, 1 camada, 10 épocas), a loss ficou alta e o modelo só produzia "Ein." no teste de overfitting. Ajustamos os hiperparâmetros para os valores do roteiro e aumentamos as épocas.

- O tempo de treinamento em CPU era alto com `max_len=100`. Reduzimos para 50 (as frases do Multi30k são curtas) e adicionamos pré-tokenização, o que melhorou bastante o desempenho.

---

## Uso de IA

Foi utilizada IA generativa (Gemini) como ferramenta auxiliar para:

- **Documentação** do projeto (estruturação deste README)
- **Ajuste de parâmetros** do modelo para obter melhores resultados e otimização do treinamento em CPU (learning rate, max_len, gradient clipping, pré-tokenização)

A arquitetura do Transformer e o fluxo de Forward/Backward foram construídos com as classes dos laboratórios anteriores, conforme exigido no roteiro.

---

## Dependências

- Python 3.13
- PyTorch
- Hugging Face Transformers
- Hugging Face Datasets

---

**Tag de entrega:** `v1.0`
