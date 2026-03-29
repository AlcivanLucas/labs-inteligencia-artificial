# LAB P206 — Tokenizador BPE e WordPiece

## Objetivo

Implementação do algoritmo Byte Pair Encoding (BPE) do zero e exploração do tokenizador WordPiece do BERT utilizando a biblioteca Hugging Face Transformers.

## Estrutura do Projeto

- `bpe_tokenizer.py` — Implementação do BPE (Tarefas 1 e 2)
- `wordpiece_integration.py` — Integração com WordPiece do BERT (Tarefa 3)

## Como Executar

```bash
pip install transformers
python bpe_tokenizer.py
python wordpiece_integration.py
```

## Sobre os Sinais `##` no WordPiece

Ao executar o tokenizador WordPiece do BERT na frase de teste, observamos tokens como `##mente`, `##cion`, `##almente`, entre outros. O prefixo `##` indica que aquele token é uma **sub-palavra de continuação**, ou seja, ele não inicia uma nova palavra, mas sim dá continuidade à palavra anterior. Por exemplo, a palavra "inconstitucionalmente" pode ser segmentada em `inconstitucional` + `##mente`, onde `##mente` sinaliza que é um sufixo anexado ao token precedente. Essa estratégia de sub-palavras é fundamental porque permite que o modelo processe **qualquer palavra**, mesmo aquelas que nunca foram vistas durante o treinamento. Em vez de mapear palavras desconhecidas para um token genérico `[UNK]` (o que causaria perda de informação), o WordPiece decompõe a palavra em pedaços menores já presentes no vocabulário. Assim, o modelo consegue capturar padrões morfológicos (como sufixos `-mente`, `-ção`, `-ável`) e generalizar para palavras novas, evitando o travamento diante de vocabulário desconhecido (Out-of-Vocabulary — OOV).
