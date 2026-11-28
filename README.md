# Domain-Specific Llama Fine-Tuning with QLoRA and Unsloth

Fine-tune a Llama instruct model on custom domain data using **QLoRA** and **Unsloth**, on a single consumer or free-tier GPU (e.g., Google Colab T4).

## Overview

This project adapts a pretrained Llama instruct model to a specific domain (medical, legal, finance, customer support, etc.) by training lightweight LoRA adapters on top of a 4-bit quantized base model. Only a small fraction of parameters is trained, which keeps memory use and training time low.

## Tech Stack

- **Base model:** Llama-3.2 Instruct (via `unsloth/Llama-3.2-3B-Instruct`)
- **Fine-tuning method:** QLoRA (4-bit quantization + LoRA, rank 16)
- **Framework:** Unsloth, Hugging Face Transformers, TRL (`SFTTrainer`)
- **Chat template:** `llama-3.1`
- **Demo dataset:** [`mlabonne/FineTome-100k`](https://huggingface.co/datasets/mlabonne/FineTome-100k) (replace with your own domain data)

## Pipeline

1. **Install** dependencies: `unsloth`, `transformers`, `trl`
2. **Load** the base model in 4-bit with a 2048-token context
3. **Attach LoRA adapters** to all attention and MLP projection layers (`q, k, v, o, gate, up, down`)
4. **Load and format** the dataset into the Llama chat template
5. **Train** with `SFTTrainer`
6. **Save** the adapter to `finetuned_model/`
7. **Run inference** with the fine-tuned model

## Training Configuration

| Parameter | Value |
|---|---|
| Max sequence length | 2048 |
| Quantization | 4-bit |
| LoRA rank (r) | 16 |
| Batch size per device | 2 |
| Gradient accumulation | 4 |
| Learning rate | 2e-4 |
| Warmup steps | 5 |
| Max steps | 60 |
| Precision | bf16 if supported, else fp16 |

## Using Your Own Domain Data

Replace the dataset loading step with your own data in ShareGPT-style conversation format:

```python
dataset = load_dataset("your-username/your-domain-dataset", split="train")
dataset = standardize_sharegpt(dataset)
```

Each example should look like:

```json
{"conversations": [
  {"role": "user", "content": "Your domain question"},
  {"role": "assistant", "content": "Your domain answer"}
]}
```

For real domain adaptation, increase `max_steps` (or set `num_train_epochs`) beyond the 60-step demo run.

## Inference Example

```python
prompt = "What are the key principles of investment?"
formatted = inference_tokenizer.apply_chat_template(
    [{"role": "user", "content": prompt}], tokenize=False
)
inputs = inference_tokenizer(formatted, return_tensors="pt").to("cuda")
output = inference_model.generate(**inputs, max_new_tokens=512, temperature=0.7, do_sample=True)
print(inference_tokenizer.batch_decode(output, skip_special_tokens=True)[0])
```

## Requirements

- Python 3.10+
- NVIDIA GPU with CUDA (a free Colab T4 works)
- `pip install unsloth transformers trl`

## Project Structure

```
.
├── Finetuning_Llama3_2_3B.ipynb   # Training and inference notebook
├── finetuned_model/               # Saved LoRA adapter (generated)
└── README.md
```

## License

Check the license of the base model (Llama 3.2 Community License) and of your dataset before redistributing.