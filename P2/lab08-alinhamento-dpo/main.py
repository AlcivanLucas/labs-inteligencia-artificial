import os
from dotenv import load_dotenv


def main():
    load_dotenv()

    if not os.getenv('HF_TOKEN'):
        raise SystemExit(
            'Erro: HF_TOKEN nao encontrado.\n'
            'Crie um arquivo .env baseado em .env.example e adicione seu token.'
        )

    print('=== Laboratorio 08 -- Alinhamento com DPO ===')
    print('Modelo: TinyLlama/TinyLlama-1.1B-Chat-v1.0\n')

    from dataset_builder import load_hhh_dataset
    print('[1/4] Carregando dataset HHH...')
    dataset = load_hhh_dataset()

    from train_dpo import carregar_modelo, aplicar_lora, treinar
    print('\n[2/4] Carregando modelo base...')
    model, tokenizer = carregar_modelo()

    print('\n[3/4] Aplicando LoRA e treinando com DPO...')
    model = aplicar_lora(model)
    model, tokenizer = treinar(model, tokenizer, dataset)

    print('\n[4/4] Validando alinhamento...')
    from validate import validar
    validar(model, tokenizer)

    print('\n=== Pipeline concluido! ===')


if __name__ == '__main__':
    main()
