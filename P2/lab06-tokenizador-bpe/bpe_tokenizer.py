import re
from collections import defaultdict

def get_stats(vocab):
    """
    Tarefa 1: O Motor de Frequências
    Calcula a frequência de todos os pares adjacentes de caracteres/símbolos.
    """
    pairs = defaultdict(int)
    for word, frequency in vocab.items():
        symbols = word.split()
        for i in range(len(symbols) - 1):
            pairs[symbols[i], symbols[i+1]] += frequency
    return pairs


def main():
    # Inicialização do vocabulário conforme o documento
    vocab = {
        'l o w </w>': 5,
        'l o w e r </w>': 2,
        'n e w e s t </w>': 6,
        'w i d e s t </w>': 3
    }

    print("Vocabulário Inicial:")
    for word, freq in vocab.items():
        print(f"'{word}': {freq}")
    print("-" * 30)

    # Validação da Tarefa 1
    stats = get_stats(vocab)
    print("Frequência dos Pares (Tarefa 1):")
    sorted_stats = sorted(stats.items(), key=lambda x: x[1], reverse=True)
    for pair, freq in sorted_stats:
        print(f"{pair}: {freq}")
    
    if stats[('e', 's')] == 9:
        print("\nValidação Tarefa 1: SUCESSO (Par ('e', 's') tem contagem 9)")
    else:
        print(f"\nValidação Tarefa 1: FALHA (Par ('e', 's') tem contagem {stats.get(('e', 's'), 0)}, esperado 9)")


if __name__ == "__main__":
    main()
