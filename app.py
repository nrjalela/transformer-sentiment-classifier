import re
import math
import torch
import torch.nn as nn
import gradio as gr

# ──────────────────────────────────────────────
# 1. Model Architecture — exact match to saved weights
# ──────────────────────────────────────────────

class TokenEmbedding(nn.Module):
    def __init__(self, vocab_size, embed_dim):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
    def forward(self, x):
        return self.embedding(x)

class PositionalEncoding(nn.Module):
    def __init__(self, embed_dim, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, embed_dim)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, embed_dim, 2).float() * (-math.log(10000.0) / embed_dim))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))
    def forward(self, x):
        return x + self.pe[:, : x.size(1), :]

class EmbeddingLayer(nn.Module):
    def __init__(self, vocab_size, embed_dim, max_len=5000):
        super().__init__()
        self.token_embed         = TokenEmbedding(vocab_size, embed_dim)
        self.positional_encoding = PositionalEncoding(embed_dim, max_len)
    def forward(self, x):
        return self.positional_encoding(self.token_embed(x))

def scaled_dot_product_attention(q, k, v):
    d_k = q.size(-1)
    scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(d_k)
    return torch.matmul(torch.softmax(scores, dim=-1), v)

class MultiHeadAttention(nn.Module):
    def __init__(self, embed_dim, num_heads):
        super().__init__()
        self.d_k        = embed_dim // num_heads
        self.num_heads  = num_heads
        self.q_linear   = nn.Linear(embed_dim, embed_dim)
        self.k_linear   = nn.Linear(embed_dim, embed_dim)
        self.v_linear   = nn.Linear(embed_dim, embed_dim)
        self.out_linear = nn.Linear(embed_dim, embed_dim)
    def forward(self, x, mask=None):
        B, L, E = x.size()
        H = self.num_heads
        q = self.q_linear(x).view(B, L, H, self.d_k).transpose(1, 2)
        k = self.k_linear(x).view(B, L, H, self.d_k).transpose(1, 2)
        v = self.v_linear(x).view(B, L, H, self.d_k).transpose(1, 2)
        out = scaled_dot_product_attention(q, k, v)
        return self.out_linear(out.transpose(1, 2).contiguous().view(B, L, E))

class PositionwiseFeedForward(nn.Module):
    def __init__(self, embed_dim, ff_dim):
        super().__init__()
        self.linear1 = nn.Linear(embed_dim, ff_dim)
        self.relu    = nn.ReLU()
        self.linear2 = nn.Linear(ff_dim, embed_dim)
    def forward(self, x):
        return self.linear2(self.relu(self.linear1(x)))

class TransformerEncoderBlock(nn.Module):
    def __init__(self, embed_dim, num_heads, ff_dim, dropout=0.1):
        super().__init__()
        self.attn     = MultiHeadAttention(embed_dim, num_heads)
        self.ff       = PositionwiseFeedForward(embed_dim, ff_dim)
        self.norm1    = nn.LayerNorm(embed_dim)
        self.norm2    = nn.LayerNorm(embed_dim)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
    def forward(self, x, mask=None):
        x = self.norm1(x + self.dropout1(self.attn(x, mask)))
        x = self.norm2(x + self.dropout2(self.ff(x)))
        return x

class TransformerClassifier(nn.Module):
    def __init__(self, vocab_size, embed_dim, num_heads, ff_dim,
                 num_layers, num_classes=2, max_len=5000, dropout=0.1):
        super().__init__()
        self.embedding      = EmbeddingLayer(vocab_size, embed_dim, max_len)
        self.encoder_layers = nn.ModuleList([
            TransformerEncoderBlock(embed_dim, num_heads, ff_dim, dropout)
            for _ in range(num_layers)
        ])
        self.dropout = nn.Dropout(dropout)
        self.fc      = nn.Linear(embed_dim, num_classes)
    def forward(self, x, mask=None):
        x = self.embedding(x)
        for layer in self.encoder_layers:
            x = layer(x, mask)
        return self.fc(self.dropout(x.mean(dim=1)))

# ──────────────────────────────────────────────
# 2. Tokenizer & Vocab
# ──────────────────────────────────────────────

def simple_tokenizer(text):
    return re.findall(r"\b\w+\b", text.lower())

def build_vocab(min_freq=2):
    from datasets import load_dataset
    from collections import Counter
    print("Building vocab...")
    counter = Counter()
    for item in load_dataset("imdb")["train"]:
        counter.update(simple_tokenizer(item["text"]))
    vocab = {"<pad>": 0, "<unk>": 1}
    for word, freq in counter.items():
        if freq >= min_freq:
            vocab[word] = len(vocab)
    print(f"Vocab: {len(vocab):,} tokens")
    return vocab

def encode(text, vocab, max_len=512):
    ids = [vocab.get(t, 1) for t in simple_tokenizer(text)][:max_len]
    return torch.tensor(ids, dtype=torch.long).unsqueeze(0)

# ──────────────────────────────────────────────
# 3. Load model
# ──────────────────────────────────────────────

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
vocab  = build_vocab()
model  = TransformerClassifier(
    vocab_size=len(vocab), embed_dim=128, num_heads=8,
    ff_dim=512, num_layers=2, num_classes=2, max_len=5000,
)
model.load_state_dict(torch.load("transformer_classifier_imdb.pt", map_location=DEVICE))
model.to(DEVICE)
model.eval()
print(f"Model ready on {DEVICE}")

# ──────────────────────────────────────────────
# 4. Predict
# ──────────────────────────────────────────────

PLACEHOLDER = """
<div style="height:140px; display:flex; align-items:center; justify-content:center;
            border:1px dashed rgba(255,255,255,0.1); border-radius:16px;">
  <p style="font-family:system-ui,sans-serif; font-size:13px;
             color:rgba(255,255,255,0.2); margin:0; letter-spacing:0.02em;">
    Your result will appear here
  </p>
</div>"""

def predict(text):
    if not text or not text.strip() or len(simple_tokenizer(text)) < 3:
        return PLACEHOLDER

    with torch.no_grad():
        probs = torch.softmax(model(encode(text, vocab).to(DEVICE)), dim=-1)[0]

    pos      = probs[1].item()
    neg      = probs[0].item()
    positive = pos >= neg
    conf     = max(pos, neg) * 100
    label    = "Positive" if positive else "Negative"
    color    = "#4ade80" if positive else "#f87171"
    icon     = "👍" if positive else "👎"
    bar_pos  = f"{pos*100:.0f}%"
    bar_neg  = f"{neg*100:.0f}%"

    return f"""
<div style="font-family:system-ui,sans-serif; color:#fff; display:flex; flex-direction:column; gap:10px;">

  <div style="display:flex; align-items:center; gap:16px;
              background:rgba(255,255,255,0.06); border:1px solid rgba(255,255,255,0.1);
              border-radius:16px; padding:18px 22px;">
    <span style="font-size:32px; line-height:1; flex-shrink:0;">{icon}</span>
    <div style="flex:1;">
      <div style="font-size:22px; font-weight:600; color:{color}; line-height:1.2;">{label}</div>
      <div style="font-size:12px; color:rgba(255,255,255,0.38); margin-top:4px; letter-spacing:0.02em;">{conf:.1f}% confidence</div>
    </div>
  </div>

  <div style="background:rgba(255,255,255,0.04); border:1px solid rgba(255,255,255,0.08);
              border-radius:12px; padding:14px 18px;">
    <p style="font-size:10px; color:rgba(255,255,255,0.25); letter-spacing:.1em;
               margin:0 0 12px; text-transform:uppercase;">Probabilities</p>

    <div style="display:flex; align-items:center; gap:10px; margin-bottom:8px;">
      <span style="font-size:12px; color:rgba(255,255,255,0.5); width:54px; flex-shrink:0;">Positive</span>
      <div style="flex:1; height:6px; background:rgba(255,255,255,0.07); border-radius:3px; overflow:hidden;">
        <div style="width:{bar_pos}; height:100%; background:#4ade80; border-radius:3px;"></div>
      </div>
      <span style="font-size:12px; color:rgba(255,255,255,0.4); width:36px; text-align:right;">{pos*100:.1f}%</span>
    </div>

    <div style="display:flex; align-items:center; gap:10px;">
      <span style="font-size:12px; color:rgba(255,255,255,0.5); width:54px; flex-shrink:0;">Negative</span>
      <div style="flex:1; height:6px; background:rgba(255,255,255,0.07); border-radius:3px; overflow:hidden;">
        <div style="width:{bar_neg}; height:100%; background:#f87171; border-radius:3px;"></div>
      </div>
      <span style="font-size:12px; color:rgba(255,255,255,0.4); width:36px; text-align:right;">{neg*100:.1f}%</span>
    </div>
  </div>

</div>"""

# ──────────────────────────────────────────────
# 5. UI Strings
# ──────────────────────────────────────────────

HEADER = """
<div style="font-family:system-ui,sans-serif; text-align:center; padding:36px 0 24px;">
  <div style="width:48px; height:48px; border-radius:14px; margin:0 auto 14px;
              background:linear-gradient(135deg,#6c63ff,#3b82f6);
              display:flex; align-items:center; justify-content:center; font-size:22px;">🎬</div>
  <h1 style="font-size:22px; font-weight:600; color:#fff; margin:0 0 6px; letter-spacing:-0.01em;">
    Movie Sentiment Classifier
  </h1>
  <p style="font-size:12px; color:rgba(255,255,255,0.35); margin:0; letter-spacing:0.02em;">
    Transformer built from scratch in PyTorch &nbsp;·&nbsp; No pretrained weights
  </p>
</div>"""

MODEL_CARD = """
<div style="font-family:system-ui,sans-serif; color:#fff;
            background:rgba(255,255,255,0.04); border:1px solid rgba(255,255,255,0.09);
            border-radius:16px; padding:22px 20px; height:100%;">

  <p style="font-size:10px; color:rgba(255,255,255,0.25); letter-spacing:.1em;
             margin:0 0 14px; text-transform:uppercase;">Model card</p>

  <p style="font-size:13px; color:rgba(255,255,255,0.6); line-height:1.75; margin:0 0 18px;">
    Custom Transformer encoder trained on IMDb for binary sentiment classification.
    Built entirely from scratch — no HuggingFace models or pretrained weights.
  </p>

  <div style="height:1px; background:rgba(255,255,255,0.07); margin-bottom:18px;"></div>

  <div style="display:grid; grid-template-columns:1fr 1fr; gap:8px; margin-bottom:18px;">
    <div style="background:rgba(255,255,255,0.05); border-radius:10px; padding:10px 12px;">
      <div style="font-size:18px; font-weight:600; color:#a78bfa;">83%</div>
      <div style="font-size:10px; color:rgba(255,255,255,0.3); margin-top:3px;">Test accuracy</div>
    </div>
    <div style="background:rgba(255,255,255,0.05); border-radius:10px; padding:10px 12px;">
      <div style="font-size:18px; font-weight:600; color:#a78bfa;">25k</div>
      <div style="font-size:10px; color:rgba(255,255,255,0.3); margin-top:3px;">Test samples</div>
    </div>
    <div style="background:rgba(255,255,255,0.05); border-radius:10px; padding:10px 12px;">
      <div style="font-size:18px; font-weight:600; color:#a78bfa;">8</div>
      <div style="font-size:10px; color:rgba(255,255,255,0.3); margin-top:3px;">Attention heads</div>
    </div>
    <div style="background:rgba(255,255,255,0.05); border-radius:10px; padding:10px 12px;">
      <div style="font-size:18px; font-weight:600; color:#a78bfa;">128</div>
      <div style="font-size:10px; color:rgba(255,255,255,0.3); margin-top:3px;">Embedding dim</div>
    </div>
  </div>

  <div style="height:1px; background:rgba(255,255,255,0.07); margin-bottom:16px;"></div>

  <p style="font-size:10px; color:rgba(255,255,255,0.25); letter-spacing:.1em;
             margin:0 0 10px; text-transform:uppercase;">Architecture</p>
  <div style="font-size:12px; color:rgba(255,255,255,0.45); line-height:2;">
    Token Embedding &nbsp;(dim=128)<br>
    Positional Encoding &nbsp;(sinusoidal)<br>
    Multi-Head Self-Attention &nbsp;×2<br>
    Feedforward Network &nbsp;(dim=512)<br>
    Residual + LayerNorm<br>
    Mean Pooling &rarr; Linear Classifier
  </div>

  <div style="height:1px; background:rgba(255,255,255,0.07); margin:16px 0 14px;"></div>

  <p style="font-size:11px; color:rgba(255,255,255,0.25); margin:0 0 4px;">
    SIT770 NLP &nbsp;·&nbsp; Deakin University &nbsp;·&nbsp; Task 7.2HD
  </p>
  <a href="https://github.com/nrjalela" target="_blank"
     style="font-size:11px; color:#818cf8; text-decoration:none; letter-spacing:0.01em;">
    github.com/nrjalela
  </a>
</div>"""

EXAMPLES = [
    "This film was an absolute masterpiece. Captivating performances, flawless direction.",
    "Terrible waste of time. The plot made no sense, acting was wooden throughout.",
    "Stunning visuals but pacing issues stopped me from fully enjoying it.",
    "One of the best movies this year. A genuine emotional rollercoaster.",
    "I fell asleep halfway through. Completely forgettable and disappointing.",
]

# ──────────────────────────────────────────────
# 6. CSS
# ──────────────────────────────────────────────

CSS = """
html, body {
    height: 100vh !important;
    overflow: hidden !important;
    margin: 0 !important;
}

.gradio-container {
    background: linear-gradient(140deg, #0f0c29 0%, #1c1060 55%, #24243e 100%) !important;
    min-height: 100vh !important;
    max-width: 100% !important;
    width: 100% !important;
    margin: 0 !important;
    padding: 0 48px !important;
}

.main { max-width: 100% !important; }
.wrap { max-width: 100% !important; }

footer { display: none !important; }

/* Transparent block wrappers */
.block {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    padding: 0 !important;
}

/* Textbox */
textarea {
    background: rgba(255,255,255,0.07) !important;
    border: 1px solid rgba(255,255,255,0.12) !important;
    border-radius: 14px !important;
    color: #fff !important;
    font-size: 14px !important;
    line-height: 1.7 !important;
    caret-color: #a78bfa !important;
    resize: none !important;
    transition: border-color 0.2s, box-shadow 0.2s !important;
}
textarea::placeholder { color: rgba(255,255,255,0.25) !important; }
textarea:focus {
    border-color: rgba(108,99,255,0.55) !important;
    box-shadow: 0 0 0 3px rgba(108,99,255,0.12) !important;
    outline: none !important;
}

/* Hide textbox label */
.svelte-1f354ld > label { display: none !important; }

/* Examples */
.examples-holder { background: transparent !important; padding: 0 !important; }
.examples { background: transparent !important; border: none !important; }
table.examples { background: transparent !important; }
.examples td {
    background: rgba(255,255,255,0.05) !important;
    border: 1px solid rgba(255,255,255,0.08) !important;
    border-radius: 8px !important;
    color: rgba(255,255,255,0.5) !important;
    font-size: 12px !important;
    transition: background 0.15s, color 0.15s !important;
}
.examples td:hover {
    background: rgba(255,255,255,0.1) !important;
    color: rgba(255,255,255,0.85) !important;
    cursor: pointer !important;
}
.examples-header {
    color: rgba(255,255,255,0.25) !important;
    font-size: 10px !important;
    letter-spacing: 0.08em !important;
    text-transform: uppercase !important;
    font-family: system-ui, sans-serif !important;
}

/* Result output */
#result-out { background: transparent !important; border: none !important; padding: 0 !important; }
#result-out > div { background: transparent !important; }
"""

# ──────────────────────────────────────────────
# 7. Gradio App
# ──────────────────────────────────────────────

with gr.Blocks(css=CSS, title="Movie Sentiment Classifier", theme=gr.themes.Base()) as demo:

    gr.HTML(HEADER)

    with gr.Row(equal_height=True):

        # Left — input, examples, result
        with gr.Column(scale=3):

            review_input = gr.Textbox(
                placeholder="Type or paste a movie review and press Enter...",
                lines=5,
                max_lines=7,
                show_label=False,
                container=False,
            )

            gr.Examples(
                examples=EXAMPLES,
                inputs=review_input,
                label="Try an example",
                examples_per_page=5,
            )

            gr.HTML('<div style="height:1px; background:rgba(255,255,255,0.07); margin:16px 0;"></div>')

            result_out = gr.HTML(value=PLACEHOLDER, elem_id="result-out")

        # Spacer
        with gr.Column(scale=0, min_width=24):
            gr.HTML("")

        # Right — model card
        with gr.Column(scale=2):
            gr.HTML(MODEL_CARD)

    # Footer
    gr.HTML("""
    <div style="font-family:system-ui,sans-serif; text-align:center;
                font-size:11px; color:rgba(255,255,255,0.15);
                padding:20px 0 28px; letter-spacing:0.02em;">
      Nihar Jalela &nbsp;·&nbsp; Master of Applied AI, Deakin University
    </div>""")

    review_input.submit(fn=predict, inputs=review_input, outputs=result_out)
    review_input.change(fn=predict, inputs=review_input, outputs=result_out)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
