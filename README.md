# Multilingual Transformer Translator

## Project Structure

```
multilingual_translator/
├── notebooks/
│   └── transformer_translator.ipynb   ← Transformer in Keras 
├── ui/
│   ├── translator_app.py              ← Desktop UI (run in VS Code)
│   └── translator_backend.py          ← Translation engine
├── model/                             ← Saved weights
└── requirements.txt
```

---

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Transformer Architecture (Jupyter)
```bash
cd notebooks
jupyter notebook transformer_translator.ipynb
```

This notebook:
- Positional Encoding
- Multi-Head Self-Attention
- Encoder / Decoder architecture
- Custom learning rate schedule
- Training on a toy EN→FR dataset
- Greedy decoding for inference

### 3. Run the Desktop UI (VS Code)
```bash
cd ui
python translator_app.py
```

The UI will **automatically download** the required pretrained model on first use (~300MB per language pair).

---
