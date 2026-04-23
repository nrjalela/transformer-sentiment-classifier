# 🎬 Transformer Sentiment Classifier

> A custom Transformer encoder built **from scratch in PyTorch**, trained on the IMDb Movie Reviews dataset for binary sentiment classification (Positive / Negative).

[![Python](https://img.shields.io/badge/Python-3.12-blue)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-orange)](https://pytorch.org)
[![HuggingFace Spaces](https://img.shields.io/badge/🤗%20Demo-Hugging%20Face-yellow)](https://huggingface.co/spaces/nrjalela/transformer-sentiment-classifier)
[![Deakin University](https://img.shields.io/badge/Deakin-Master%20of%20Applied%20AI-red)](https://www.deakin.edu.au)

---

## 🚀 Live Demo

Try the model instantly — no setup required:

👉 **https://huggingface.co/spaces/nrj2801/transformer-sentiment-classifier**

Type any movie review and get a real-time Positive / Negative prediction with confidence score.

---

## 🧠 What Makes This Different

Most sentiment classifiers fine-tune a pretrained BERT or RoBERTa model. This one builds the **entire Transformer architecture from the ground up** — every weight, every attention head, every residual connection — using only PyTorch primitives. No `transformers` library, no pretrained weights.

This means the model genuinely learned language structure from scratch on raw IMDb text.

---

## 📐 Architecture

```
Input Text
    │
    ▼
Token Embedding (vocab_size=47010, dim=128)
    │
    ▼
Positional Encoding (sinusoidal, max_len=5000)
    │
    ▼
┌─────────────────────────────────────┐
│   Transformer Encoder Block x2      │
│                                     │
│   Multi-Head Self-Attention         │
│   (8 heads, d_k=16 per head)        │
│   + Residual Connection             │
│   + Layer Normalization             │
│                                     │
│   Position-wise Feedforward         │
│   (dim=128 → 512 → 128)            │
│   + Residual Connection             │
│   + Layer Normalization             │
└─────────────────────────────────────┘
    │
    ▼
Global Mean Pooling (over sequence)
    │
    ▼
Dropout (p=0.1)
    │
    ▼
Linear Classifier (128 → 2)
    │
    ▼
Positive / Negative
```

| Component | Detail |
|---|---|
| Embedding Dimension | 128 |
| Attention Heads | 8 |
| Encoder Layers | 2 |
| Feedforward Dimension | 512 |
| Vocabulary Size | 47,010 |
| Pooling Strategy | Global Mean |
| Optimizer | Adam (lr=1e-4) |
| Loss | CrossEntropyLoss |

---

## 📊 Results

### Training Performance (5 Epochs)

| Epoch | Train Loss | Val Loss | Train Acc | Val Acc |
|-------|-----------|---------|-----------|---------|
| 1 | 0.6604 | 0.5683 | 58.46% | 70.92% |
| 2 | 0.4804 | 0.4267 | 76.71% | 80.30% |
| 3 | 0.3937 | 0.3901 | 81.93% | 82.20% |
| 4 | 0.3477 | 0.3657 | 84.58% | 83.81% |
| 5 | 0.3116 | 0.3779 | 86.50% | **83.01%** |

### Classification Report (25,000 Test Samples)

| Class | Precision | Recall | F1-Score |
|-------|-----------|--------|----------|
| Negative | 0.79 | 0.90 | 0.84 |
| Positive | 0.89 | 0.76 | 0.82 |
| **Overall Accuracy** | | | **83%** |
| Macro Avg | 0.84 | 0.83 | 0.83 |

> 83% accuracy is **competitive with non-pretrained transformer baselines** on IMDb. BERT fine-tuned achieves ~94%, but uses 110M pretrained parameters. This model trains from zero.

---

## 📁 Repository Structure

```
transformer-sentiment-classifier/
│
├── app.py                          # Gradio demo (Hugging Face Spaces)
├── requirements.txt                # Dependencies
├── transformer_classifier_imdb.pt  # Saved model weights
│
├── SIT770_S223040509_NiharJalela_7_2HD.ipynb  # Original training notebook
│
└── README.md
```

---

## 🛠️ Run Locally

### 1. Clone the repo
```bash
git clone https://github.com/nrjalela/transformer-sentiment-classifier
cd transformer-sentiment-classifier
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Launch the Gradio demo
```bash
python app.py
```

Open `http://localhost:7860` in your browser.

---

## 📦 Requirements

```
torch
datasets
scikit-learn
gradio
```

---

## 🔍 How It Works

1. **Tokenization** — Custom regex-based tokenizer splits raw text into word tokens
2. **Encoding** — Tokens are mapped to integer indices using a vocabulary built from the training set
3. **Embedding** — Token indices → 128-dimensional dense vectors
4. **Positional Encoding** — Sinusoidal position signals added so the model understands word order
5. **Self-Attention** — 8 attention heads compute contextual relationships between every word pair
6. **Pooling** — Sequence output is averaged across all token positions
7. **Classification** — Final linear layer maps to Positive / Negative logit

---

## 📚 Dataset

**IMDb Movie Reviews** — Binary sentiment classification benchmark
- 25,000 training reviews
- 25,000 test reviews
- Labels: Positive (1) / Negative (0)
- Source: [Hugging Face Datasets](https://huggingface.co/datasets/imdb)


---

## 👤 Author

**nrj**
Applied AI 
📍 Melbourne, Australia 
🔗 [GitHub: nrjalela](https://github.com/nrjalela)