import os
import torch
from dotenv import load_dotenv
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model, TaskType
from trl import DPOTrainer

load_dotenv()

MODEL_ID = 'TinyLlama/TinyLlama-1.1B-Chat-v1.0'
BETA = 0.1


def carregar_modelo():
    hf_token = os.getenv('HF_TOKEN')
    if not hf_token:
        raise ValueError('HF_TOKEN nao configurado no arquivo .env')

    use_cuda = torch.cuda.is_available()
    dtype = torch.float16 if use_cuda else torch.float32
    print(f'Dispositivo: {"cuda" if use_cuda else "cpu"} | dtype: {dtype}')

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, token=hf_token)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = 'left'

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=dtype,
        device_map='auto',
        token=hf_token,
    )
    model.config.use_cache = False
    print(f'Modelo carregado: {MODEL_ID}')
    return model, tokenizer


def aplicar_lora(model):
    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=['q_proj', 'v_proj'],
        lora_dropout=0.05,
        bias='none',
        task_type=TaskType.CAUSAL_LM,
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    print('Modelo Ator pronto (pesos LoRA treinaveis)')
    print('Modelo de Referencia: pesos base congelados (via PEFT)')
    return model


def treinar(model, tokenizer, dataset):
    use_cuda = torch.cuda.is_available()
    USE_DPO_CONFIG = False

    try:
        from trl import DPOConfig
        training_args = DPOConfig(
            output_dir='./dpo_output',
            num_train_epochs=3,
            per_device_train_batch_size=1,
            gradient_accumulation_steps=4,
            learning_rate=2e-4,
            optim='paged_adamw_32bit' if use_cuda else 'adamw_torch',
            fp16=use_cuda,
            bf16=False,
            logging_steps=5,
            save_strategy='no',
            beta=BETA,
            max_length=512,
            remove_unused_columns=False,
            report_to='none',
        )
        USE_DPO_CONFIG = True
        print('DPOConfig configurado (TRL >= 0.7)')
    except (ImportError, TypeError):
        from transformers import TrainingArguments
        training_args = TrainingArguments(
            output_dir='./dpo_output',
            num_train_epochs=3,
            per_device_train_batch_size=1,
            gradient_accumulation_steps=4,
            learning_rate=2e-4,
            optim='paged_adamw_32bit' if use_cuda else 'adamw_torch',
            fp16=use_cuda,
            logging_steps=5,
            save_strategy='no',
            remove_unused_columns=False,
            report_to='none',
        )
        print('TrainingArguments configurado (fallback)')

    trainer_kwargs = dict(
        model=model,
        ref_model=None,
        args=training_args,
        train_dataset=dataset,
    )
    if not USE_DPO_CONFIG:
        trainer_kwargs['beta'] = BETA

    try:
        trainer = DPOTrainer(**trainer_kwargs, processing_class=tokenizer)
    except TypeError:
        trainer = DPOTrainer(**trainer_kwargs, tokenizer=tokenizer)

    print(f'\nIniciando treinamento DPO (beta={BETA})...')
    trainer.train()
    print('Treinamento concluido!')
    return model, tokenizer
