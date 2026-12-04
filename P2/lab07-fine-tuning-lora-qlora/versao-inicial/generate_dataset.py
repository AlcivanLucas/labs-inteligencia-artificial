import json
import random
import os
from openai import OpenAI

# The pre-configured client uses gpt-4.1-mini/nano by default.
client = OpenAI()

def generate_synthetic_data(num_samples=60):
    """
    Generates synthetic instruction-response pairs using OpenAI API.
    Focus: Python programming and Data Science.
    """
    prompt_system = "Você é um assistente especializado em Python e Ciência de Dados. Gere pares de instrução e resposta curta e técnica em português."
    
    topics = [
        "Pandas data manipulation",
        "Matplotlib visualization",
        "Scikit-learn machine learning",
        "Python list comprehensions",
        "SQL queries for data analysis",
        "Deep learning with PyTorch",
        "Data cleaning techniques",
        "Statistical analysis with NumPy"
    ]
    
    dataset = []
    print(f"Gerando {num_samples} amostras...")
    
    for i in range(num_samples):
        topic = random.choice(topics)
        try:
            # Using gpt-4.1-mini as specified in the environment
            response = client.chat.completions.create(
                model="gpt-4.1-mini",
                messages=[
                    {"role": "system", "content": prompt_system},
                    {"role": "user", "content": f"Gere uma instrução (pergunta) e uma resposta sobre {topic}. Formato JSON: {{\"instruction\": \"...\", \"response\": \"...\"}}"}
                ]
                # Removing response_format as it might be causing issues with this specific model
            )
            content = response.choices[0].message.content
            # Try to parse JSON from content
            try:
                # Basic cleaning if needed
                if "```json" in content:
                    content = content.split("```json")[1].split("```")[0].strip()
                data = json.loads(content)
                if "instruction" in data and "response" in data:
                    dataset.append(data)
                    if len(dataset) % 10 == 0:
                        print(f"{len(dataset)} amostras geradas com sucesso.")
            except:
                print("Falha ao parsear JSON, tentando novamente...")
                
            if len(dataset) >= num_samples:
                break
        except Exception as e:
            print(f"Erro na API: {e}")
            
    return dataset

def save_jsonl(data, filename):
    with open(filename, 'w', encoding='utf-8') as f:
        for entry in data:
            f.write(json.dumps(entry, ensure_ascii=False) + '\n')

if __name__ == "__main__":
    # Generate 60 pairs
    full_dataset = generate_synthetic_data(60)
    
    if len(full_dataset) < 50:
        print(f"Aviso: Apenas {len(full_dataset)} amostras foram geradas.")
    
    # Shuffle and split (90% train, 10% test)
    random.shuffle(full_dataset)
    split_idx = int(len(full_dataset) * 0.9)
    train_data = full_dataset[:split_idx]
    test_data = full_dataset[split_idx:]
    
    save_jsonl(train_data, '/home/ubuntu/LAB_P104_FULL_TRANSFORMER/train_dataset.jsonl')
    save_jsonl(test_data, '/home/ubuntu/LAB_P104_FULL_TRANSFORMER/test_dataset.jsonl')
    
    print(f"Dataset gerado com sucesso!")
    print(f"Treino: {len(train_data)} amostras em train_dataset.jsonl")
    print(f"Teste: {len(test_data)} amostras em test_dataset.jsonl")
