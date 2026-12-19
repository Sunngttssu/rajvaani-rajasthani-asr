# RajVaani — Multi-Dialect Rajasthani ASR (BHASHINI Hackathon)

[![Kaggle Notebook](https://img.shields.io/badge/Kaggle-Training%20Notebook-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/code/shivaang78987/bhashini-hackathon-training)
[![Base Model](https://img.shields.io/badge/Base%20Model-Whisper--Medium-412991?logo=openai&logoColor=white)](https://huggingface.co/openai/whisper-medium)
[![PEFT](https://img.shields.io/badge/Fine--Tuning-8--bit%20QLoRA-FF6F00)](https://github.com/huggingface/peft)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-DDP%20%7C%20FP16-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)

**RajVaani** (built by **Team AnuvaadAI** for the **BHASHINI Hackathon**) is a parameter-efficient Automatic Speech Recognition (ASR) pipeline that adapts **OpenAI Whisper-Medium** to transcribe six low-resource Rajasthani dialects directly into **Devanagari script** using a lightweight **~560 MB 8-bit QLoRA adapter** (`rajvaani_final_high_accuracy_adapter` v2.3).

---

## Target Dialects

Rajasthani exhibits significant phonetic and lexical variation across regions, causing off-the-shelf Hindi ASR models to degrade sharply. This pipeline targets six major dialects:

- **Marwari**
- **Mewari**
- **Dhundhari**
- **Hadoti**
- **Mewati**
- **Bagri**

---

## Model & Training Configuration

The training workflow is implemented in the [Kaggle Training Notebook](https://www.kaggle.com/code/shivaang78987/bhashini-hackathon-training) using PyTorch, Hugging Face `transformers`, `peft`, and `bitsandbytes`.

| Component | Configuration |
| :--- | :--- |
| **Base Model** | `openai/whisper-medium` (~769M parameters) |
| **Quantization** | 8-bit base model loading via `bitsandbytes` |
| **Adapter Method** | Full-linear QLoRA (`r = 32`, `alpha = 64`) |
| **Target Modules** | `q_proj`, `k_proj`, `v_proj`, `out_proj`, `fc1`, `fc2` |
| **Compute & Parallelism** | Dual NVIDIA Tesla T4 GPUs (DDP) on Kaggle |
| **Precision & Batching** | FP16 mixed precision, effective batch size `16` |
| **LR Schedule** | Cosine learning rate decay (peak LR `1e-4`) |
| **Augmentation** | SpecAugment (frequency & time masking) |
| **Decoding Strategy** | Forced Devanagari 4-beam search decoding |
| **Checkpointing** | Automated checkpoint syncing to Hugging Face Hub |
| **Exported Artifact** | `rajvaani_final_high_accuracy_adapter` (~560 MB `.safetensors`) |

---

## Dataset & Preprocessing

- **Source Corpus:** Curated Rajasthani speech utterances from the **ARTPARK-IISc Project Vaani** (`ARTPARK-IISc/Vaani`) corpus.
- **Data Splitting:** Speaker-independent stratification to prevent speaker leakage between training and evaluation sets.
- **Audio Pipeline:** Resampled to 16 kHz mono waveforms and converted to log-Mel spectrograms via `WhisperFeatureExtractor`, paired with normalized Devanagari transcriptions.

---

## Evaluation Results (PoC v2.3)

Evaluated on a held-out benchmark of **100 unseen-speaker test clips**:

| Metric | Score | Notes |
| :--- | :---: | :--- |
| **Unseen Test CER** | **30.61%** | Overall Character Error Rate across dialects |
| **Unseen Test WER** | **59.68%** | Overall Word Error Rate across dialects |
| **Best Dialect CER** | **16.21%** | Achieved on **Mewati** dialect subset |
| **Adapter Size** | **~560 MB** | Deployable `.safetensors` LoRA weights |

---

## Repository Structure

```text
.
├── notebooks/
│   └── bhashini-hackathon-training.ipynb     # Exported Kaggle training & evaluation notebook
├── adapter/
│   └── rajvaani_final_high_accuracy_adapter/ # LoRA adapter config & .safetensors weights (or HF link)
├── scripts/
│   └── inference.py                          # Standalone CLI inference script
├── requirements.txt
└── README.md
```

---

## Quickstart: Running Inference

### 1. Install Dependencies

```bash
pip install torch transformers peft bitsandbytes accelerate librosa soundfile
```

### 2. Transcribe Audio with the Fine-Tuned Adapter

```python
import torch
import librosa
from transformers import (
    WhisperProcessor,
    WhisperForConditionalGeneration,
    BitsAndBytesConfig,
)
from peft import PeftModel

BASE_MODEL = "openai/whisper-medium"
ADAPTER_PATH = "./adapter/rajvaani_final_high_accuracy_adapter"  # or your Hugging Face repo ID

processor = WhisperProcessor.from_pretrained(BASE_MODEL, language="hi", task="transcribe")
bnb_config = BitsAndBytesConfig(load_in_8bit=True)

base_model = WhisperForConditionalGeneration.from_pretrained(
    BASE_MODEL,
    quantization_config=bnb_config,
    device_map="auto",
)
model = PeftModel.from_pretrained(base_model, ADAPTER_PATH)
model.eval()

# Load 16 kHz mono audio
audio, _ = librosa.load("sample.wav", sr=16000)
input_features = processor(
    audio, sampling_rate=16000, return_tensors="pt"
).input_features.to(device=model.device, dtype=torch.float16)

with torch.no_grad():
    predicted_ids = model.generate(
        input_features,
        num_beams=4,
        language="hi",
        task="transcribe",
    )

transcription = processor.batch_decode(predicted_ids, skip_special_tokens=True)[0]
print("Transcription:", transcription)
```

---

## Reproducing Training on Kaggle

1. Open the training notebook: [bhashini-hackathon-training on Kaggle](https://www.kaggle.com/code/shivaang78987/bhashini-hackathon-training).
2. Select **GPU T4 x2** under **Settings → Accelerator** to enable Dual-GPU DDP training.
3. Add your `HF_TOKEN` under **Add-ons → Secrets** if you want automated checkpointing to Hugging Face Hub.
4. Run all cells to execute preprocessing, 8-bit QLoRA fine-tuning, and unseen-speaker CER/WER evaluation.

---

## Roadmap

- **Data Scaling (150+ Hours):** Expand verified coverage across all 6 dialects and 26 districts using native phone recordings, permissioned regional audio, and active-learning selection.
- **Language Model Fusion:** Integrate **5-gram KenLM shallow fusion** during beam search decoding to correct dialectal word boundaries and push WER toward the **≤ 10%** target.
- **Serving Optimization:** Export merged CTranslate2 / `faster-whisper` weights for low-latency BHASHINI API integration.

---

## Team & Acknowledgments

- **Author:** V. K. Shivaang Simha ([@shivaang78987](https://www.kaggle.com/shivaang78987)) — **Team AnuvaadAI**
- **Dataset & Initiative:** [ARTPARK-IISc Project Vaani](https://vaani.iisc.ac.in/) and the **BHASHINI** National Language Translation Mission.
