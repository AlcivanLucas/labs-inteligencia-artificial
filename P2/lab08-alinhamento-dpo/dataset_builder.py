import os
from datasets import load_dataset

DATASET_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'hhh_dataset.jsonl')
REQUIRED_COLUMNS = {'prompt', 'chosen', 'rejected'}


def load_hhh_dataset(path=DATASET_PATH):
    if not os.path.exists(path):
        raise FileNotFoundError(f'Dataset não encontrado: {path}')

    dataset = load_dataset('json', data_files=path, split='train')

    missing = REQUIRED_COLUMNS - set(dataset.column_names)
    if missing:
        raise ValueError(f'Colunas ausentes no dataset: {missing}')

    print(f'Dataset carregado: {len(dataset)} exemplos')
    print(f'Colunas validadas: {dataset.column_names}')
    return dataset
