import json
import random

def get_manual_data():
    data = [
        {"instruction": "Como criar um DataFrame no Pandas a partir de um dicionário?", "response": "Use o comando `pd.DataFrame(data)`, onde `data` é o seu dicionário."},
        {"instruction": "Qual a função do `matplotlib.pyplot.plot()`?", "response": "Essa função é usada para criar gráficos de linhas a partir de dados x e y."},
        {"instruction": "Como filtrar linhas em um DataFrame Pandas onde a coluna 'idade' é maior que 30?", "response": "Use `df[df['idade'] > 30]`."},
        {"instruction": "O que é uma list comprehension em Python?", "response": "É uma forma concisa de criar listas, como `[x**2 for x in range(10)]`."},
        {"instruction": "Como carregar um arquivo CSV no Pandas?", "response": "Utilize `pd.read_csv('arquivo.csv')`."},
        {"instruction": "Como treinar um modelo no Scikit-learn?", "response": "Use o método `.fit(X, y)` no objeto do estimador escolhido."},
        {"instruction": "Qual a diferença entre `loc` e `iloc` no Pandas?", "response": "`loc` é baseado em rótulos (labels), enquanto `iloc` é baseado em posições inteiras."},
        {"instruction": "Como concatenar dois DataFrames no Pandas?", "response": "Use `pd.concat([df1, df2])`."},
        {"instruction": "Como calcular a média de uma coluna no Pandas?", "response": "Use `df['coluna'].mean()`."},
        {"instruction": "O que faz o comando `pip install`?", "response": "Ele instala pacotes Python do repositório PyPI."},
        {"instruction": "Como criar um array NumPy?", "response": "Use `np.array([1, 2, 3])`."},
        {"instruction": "Como renomear colunas no Pandas?", "response": "Use `df.rename(columns={'antigo': 'novo'}, inplace=True)`."},
        {"instruction": "O que é o `Self` em classes Python?", "response": "É uma referência à instância atual da classe, usada para acessar variáveis e métodos."},
        {"instruction": "Como remover valores nulos em um DataFrame?", "response": "Use `df.dropna()`."},
        {"instruction": "Como agrupar dados no Pandas?", "response": "Use `df.groupby('coluna').sum()` (ou outra função de agregação)."},
        {"instruction": "Como salvar um DataFrame em Excel?", "response": "Use `df.to_excel('arquivo.xlsx')`."},
        {"instruction": "Como importar a biblioteca NumPy?", "response": "Use `import numpy as np`."},
        {"instruction": "Como verificar os tipos de dados das colunas no Pandas?", "response": "Use `df.dtypes`."},
        {"instruction": "O que é um dicionário em Python?", "response": "É uma estrutura de dados de chave-valor, definida por `{}`."},
        {"instruction": "Como adicionar uma nova coluna a um DataFrame?", "response": "Use `df['nova_coluna'] = valores`."},
        {"instruction": "Como obter as primeiras 5 linhas de um DataFrame?", "response": "Use `df.head()`."},
        {"instruction": "Como obter as últimas 5 linhas de um DataFrame?", "response": "Use `df.tail()`."},
        {"instruction": "Como contar valores únicos em uma coluna?", "response": "Use `df['coluna'].value_counts()`."},
        {"instruction": "Como resetar o index de um DataFrame?", "response": "Use `df.reset_index(drop=True)`."},
        {"instruction": "Como converter uma coluna para datetime no Pandas?", "response": "Use `pd.to_datetime(df['coluna'])`."},
        {"instruction": "Como criar um gráfico de dispersão no Matplotlib?", "response": "Use `plt.scatter(x, y)`."},
        {"instruction": "Como definir o título de um gráfico no Matplotlib?", "response": "Use `plt.title('Título')`."},
        {"instruction": "Como mudar o tipo de uma coluna no Pandas?", "response": "Use `df['coluna'].astype(int)`."},
        {"instruction": "O que é o Scikit-learn?", "response": "É uma biblioteca de machine learning para Python."},
        {"instruction": "Como dividir dados em treino e teste no Scikit-learn?", "response": "Use `train_test_split(X, y, test_size=0.2)`."},
        {"instruction": "O que é o erro 'KeyError' no Python?", "response": "Ocorre quando você tenta acessar uma chave que não existe em um dicionário."},
        {"instruction": "Como iterar sobre um dicionário?", "response": "Use `for chave, valor in dicionario.items():`."},
        {"instruction": "Como ler um arquivo JSON em Python?", "response": "Use `json.load(open('arquivo.json'))`."},
        {"instruction": "Como criar uma função em Python?", "response": "Use a palavra-chave `def`, seguida do nome e parênteses."},
        {"instruction": "Como lidar com exceções em Python?", "response": "Use os blocos `try` e `except`."},
        {"instruction": "Como gerar números aleatórios com NumPy?", "response": "Use `np.random.rand(5)`."},
        {"instruction": "O que é o Pandas?", "response": "É uma biblioteca de manipulação e análise de dados para Python."},
        {"instruction": "Como instalar o Pandas?", "response": "Use `pip install pandas`."},
        {"instruction": "Como remover uma coluna de um DataFrame?", "response": "Use `df.drop(columns=['coluna'], inplace=True)`."},
        {"instruction": "Como preencher valores nulos com zero?", "response": "Use `df.fillna(0)`."},
        {"instruction": "Como obter o valor máximo de uma coluna?", "response": "Use `df['coluna'].max()`."},
        {"instruction": "Como obter o valor mínimo de uma coluna?", "response": "Use `df['coluna'].min()`."},
        {"instruction": "Como ordenar um DataFrame por uma coluna?", "response": "Use `df.sort_values(by='coluna')`."},
        {"instruction": "Como criar um ambiente virtual em Python?", "response": "Use `python -m venv nome_do_ambiente`."},
        {"instruction": "Como ativar um ambiente virtual no Linux?", "response": "Use `source nome_do_ambiente/bin/activate`."},
        {"instruction": "O que é o PyTorch?", "response": "É uma biblioteca de deep learning de código aberto."},
        {"instruction": "Como criar um tensor no PyTorch?", "response": "Use `torch.tensor([1, 2, 3])`."},
        {"instruction": "Como mover um tensor para a GPU no PyTorch?", "response": "Use `tensor.to('cuda')`."},
        {"instruction": "O que é uma tupla em Python?", "response": "É uma sequência imutável de elementos, definida por `()`."},
        {"instruction": "Como unir strings em Python?", "response": "Use o método `' '.join([s1, s2])` ou o operador `+`."},
        {"instruction": "Como formatar strings em Python?", "response": "Use f-strings: `f'Olá {nome}'`."},
        {"instruction": "Como obter o tamanho de uma lista?", "response": "Use `len(lista)`."},
        {"instruction": "Como adicionar um elemento ao final de uma lista?", "response": "Use `lista.append(elemento)`."},
        {"instruction": "Como remover o último elemento de uma lista?", "response": "Use `lista.pop()`."},
        {"instruction": "Como verificar se um elemento está em uma lista?", "response": "Use `if elemento in lista:`."},
        {"instruction": "Como inverter uma lista?", "response": "Use `lista.reverse()` ou `lista[::-1]`."},
        {"instruction": "Como limpar uma lista?", "response": "Use `lista.clear()`."},
        {"instruction": "Como copiar uma lista?", "response": "Use `lista.copy()` ou `lista[:]`."},
        {"instruction": "Como encontrar o índice de um elemento em uma lista?", "response": "Use `lista.index(elemento)`."},
        {"instruction": "Como contar as ocorrências de um elemento em uma lista?", "response": "Use `lista.count(elemento)`."}
    ]
    return data

if __name__ == "__main__":
    data = get_manual_data()
    random.shuffle(data)
    split = int(len(data) * 0.9)
    train = data[:split]
    test = data[split:]
    
    with open('/home/ubuntu/LAB_P104_FULL_TRANSFORMER/train_dataset.jsonl', 'w', encoding='utf-8') as f:
        for entry in train:
            f.write(json.dumps(entry, ensure_ascii=False) + '\n')
            
    with open('/home/ubuntu/LAB_P104_FULL_TRANSFORMER/test_dataset.jsonl', 'w', encoding='utf-8') as f:
        for entry in test:
            f.write(json.dumps(entry, ensure_ascii=False) + '\n')
            
    print(f"Dataset manual criado: {len(train)} treino, {len(test)} teste.")
