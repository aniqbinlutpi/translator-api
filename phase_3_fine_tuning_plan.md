# Pelan Pelaksanaan Fasa 3: Fine-Tuning Qwen-7B Menggunakan RTX 3090

Dokumen ini menyediakan panduan lengkap untuk melakukan proses *fine-tuning* model **Qwen/Qwen2.5-7B-Instruct** secara lokal menggunakan GPU **NVIDIA RTX 3090 (24GB VRAM)** menggunakan pustaka **Unsloth**.

---

## 1. Penyediaan Persekitaran (Environment Setup)

Memandangkan anda menggunakan GPU RTX 3090, anda mempunyai dua pilihan sistem operasi:

> [!TIP]
> **Pilihan A: Menggunakan WSL2 (Sangat Dicadangkan)**
> Pustaka AI seperti Unsloth, DeepSpeed, dan bitsandbytes dibina dan dioptimumkan untuk Linux. Menjalankan latihan di dalam WSL2 (Ubuntu) adalah jauh lebih stabil dan mempunyai prestasi (speed) yang lebih tinggi.
> 
> **Pilihan B: Windows Native**
> Boleh dijalankan, tetapi anda perlu memastikan Microsoft C++ Build Tools dipasang dan versi `bitsandbytes` khusus Windows dipasang.

### Langkah Pemasangan Pustaka (di dalam WSL2 / Terminal):

1. **Pasang PyTorch (CUDA Enabled)**:
   ```bash
   pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
   ```

2. **Pasang Unsloth (Mempunyai sokongan 2.5x ganda lebih pantas)**:
   ```bash
   pip install "unsloth[colab-new] @ git+https://github.com/unslothai/unsloth.git"
   pip install --no-deps "xformers<0.0.27" trl peft accelerator bitsandbytes
   ```

---

## 2. Langkah 1: Skrip Penyediaan Dataset (`prepare_dataset.py`)

Kita perlu menukar fail dataset mentah anda [`kelantan-malaysia.jsonl`](file:///c:/Users/Elix%20Tech/Desktop/DataSet/Kelantan/Kelantan/kelantan-malaysia.jsonl) ke format ChatML (`messages`) yang menyokong **Dua Hala** (BM ↔ Kelantan).

Cipta fail baru bernama **`prepare_dataset.py`** dan masukkan kod berikut:

```python
import json
import os

RAW_DATA_PATH = r"../Kelantan/kelantan-malaysia.jsonl"
OUTPUT_DATA_PATH = "formatted_dataset.jsonl"

def process_data():
    formatted_data = []
    
    with open(RAW_DATA_PATH, "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            
            # 1. Aliran Terjemahan: BM -> Kelantan
            entry_bm_to_kel = {
                "messages": [
                    {
                        "role": "system", 
                        "content": "Anda adalah seorang penterjemah mahir dari Bahasa Melayu Standard (BM) ke Dialek Kelantan (Bahaso Kelate)."
                    },
                    {
                        "role": "user", 
                        "content": f"Terjemahkan ke Dialek Kelantan: '{row['instruction_ms']}'"
                    },
                    {
                        "role": "assistant", 
                        "content": row["instruction_dialect"]
                    }
                ]
            }
            formatted_data.append(entry_bm_to_kel)
            
            # 2. Aliran Terjemahan: Kelantan -> BM
            entry_kel_to_bm = {
                "messages": [
                    {
                        "role": "system", 
                        "content": "Anda adalah seorang penterjemah mahir dari Dialek Kelantan (Bahaso Kelate) ke Bahasa Melayu Standard (BM)."
                    },
                    {
                        "role": "user", 
                        "content": f"Terjemahkan ke Bahasa Melayu Standard: '{row['instruction_dialect']}'"
                    },
                    {
                        "role": "assistant", 
                        "content": row["instruction_ms"]
                    }
                ]
            }
            formatted_data.append(entry_kel_to_bm)

    # Simpan hasil format ke fail jsonl baharu
    with open(OUTPUT_DATA_PATH, "w", encoding="utf-8") as out_f:
        for entry in formatted_data:
            out_f.write(json.dumps(entry) + "\n")
            
    print(f"Selesai! {len(formatted_data)} pasang sampel berjaya dijana ke '{OUTPUT_DATA_PATH}'.")

if __name__ == "__main__":
    process_data()
```

Jalankan arahan berikut di terminal untuk menyediakan dataset:
```bash
python prepare_dataset.py
```

---

## 3. Langkah 2: Skrip Latihan Fine-Tuning (`train.py`)

Gunakan GPU RTX 3090 anda untuk melatih model Qwen-7B. Pustaka Unsloth akan mengkonfigurasi QLoRA 4-bit secara automatik bagi memastikan ia hanya menggunakan sekitar **12GB - 14GB VRAM sahaja**.

Cipta fail baharu bernama **`train.py`** dan isi kod berikut:

```python
import os
import torch
from unsloth import FastLanguageModel
from datasets import load_dataset
from trl import SFTTrainer
from transformers import TrainingArguments

# 1. Konfigurasi Model
max_seq_length = 2048
model_name = "Qwen/Qwen2.5-7B-Instruct"

# Muat model dalam format 4-bit (Sangat cekap VRAM, sesuai untuk RTX 3090)
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = model_name,
    max_seq_length = max_seq_length,
    load_in_4bit = True,
)

# 2. Sediakan Adapter LoRA
model = FastLanguageModel.get_peft_model(
    model,
    r = 16, # Gandaan LoRA (Boleh dilaraskan)
    target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    lora_alpha = 16,
    lora_dropout = 0, 
    bias = "none",    
    use_gradient_checkpointing = "unsloth",
    random_state = 3407,
)

# 3. Muat Dataset Yang Telah Diformat
dataset = load_dataset("json", data_files="formatted_dataset.jsonl", split="train")

# 4. Sediakan SFT Trainer
trainer = SFTTrainer(
    model = model,
    tokenizer = tokenizer,
    train_dataset = dataset,
    dataset_text_field = "text",
    max_seq_length = max_seq_length,
    dataset_num_proc = 2,
    packing = False, # Mempercepatkan latihan untuk urutan pendek
    args = TrainingArguments(
        per_device_train_batch_size = 2,
        gradient_accumulation_steps = 4,
        warmup_steps = 5,
        max_steps = 60, # Bilangan kitaran latihan (adjust mengikut kualiti losses)
        learning_rate = 2e-4,
        fp16 = not torch.cuda.is_bf16_supported(),
        bf16 = torch.cuda.is_bf16_supported(),
        logging_steps = 1,
        optim = "adamw_8bit",
        weight_decay = 0.01,
        lr_scheduler_type = "linear",
        seed = 3407,
        output_dir = "outputs",
    ),
)

# 5. Mula Latihan
print("Memulakan proses latihan model...")
trainer.train()

# 6. Simpan Model Akhir (LoRA Weights)
model.save_pretrained_merged("qwen2.5-7b-kelantan-ft", tokenizer, save_method = "merged_16bit")
print("Model yang telah difine-tune berjaya digabungkan dan disimpan!")
```

Jalankan latihan dengan arahan:
```bash
python train.py
```

---

## 4. Langkah 3: Upload Model ke Hugging Face

Selepas tamat latihan, anda akan mendapat satu folder bernama `qwen2.5-7b-kelantan-ft` yang mengandungi model penuh. Untuk melarikannya secara percuma di API FastAPI:

1. Buat repositori model baru di Hugging Face (Contoh: `username/qwen2.5-7b-kelantan-ft`).
2. Muat naik kandungan folder tersebut ke repositori baru itu.
3. Hugging Face akan menyediakan pautan API Serverless secara automatik!

---

## 5. Langkah 4: Kemas Kini Kod API FastAPI

Sebaik sahaja model anda berada di Hugging Face, anda hanya perlu menukar satu pemboleh ubah di dalam fail [`translator.py`](file:///c:/Users/Elix%20Tech/Desktop/DataSet/Kelantan/translator-api/translator.py):

```python
# ASAL:
# MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"

# BAHARU (Gantikan dengan model fine-tuned anda):
MODEL_ID = "username/qwen2.5-7b-kelantan-ft"
```

Aplikasi FastAPI anda kini akan mengalirkan request terjemahan terus ke model fine-tuned yang sangat memahami dialek Kelantan secara semula jadi!
