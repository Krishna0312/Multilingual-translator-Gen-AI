"""
translator_backend.py
─────────────────────
Translation engine using Helsinki-NLP MarianMT (HuggingFace Transformers).
These are Transformer models — same architecture as built in the notebook,
but pretrained on millions of sentence pairs for production-level accuracy.
"""

import os
from typing import Optional
from functools import lru_cache

# ── Language configuration ──────────────────────────────────────────────────

LANGUAGES = {
    "English":    "en",
    "French":     "fr",
    "Spanish":    "es",
    "German":     "de",
    "Hindi":      "hi",
    "Arabic":     "ar",
    "Chinese":    "zh",
    "Portuguese": "pt",
    "Italian":    "it",
    "Dutch":      "nl",
    "Russian":    "ru",
    "Japanese":   "jap",
}

# Helsinki-NLP model map: (src_code, tgt_code) → HuggingFace model name
MODEL_MAP = {
    ("en", "fr"):  "Helsinki-NLP/opus-mt-en-fr",
    ("fr", "en"):  "Helsinki-NLP/opus-mt-fr-en",
    ("en", "es"):  "Helsinki-NLP/opus-mt-en-es",
    ("es", "en"):  "Helsinki-NLP/opus-mt-es-en",
    ("en", "de"):  "Helsinki-NLP/opus-mt-en-de",
    ("de", "en"):  "Helsinki-NLP/opus-mt-de-en",
    ("en", "hi"):  "Helsinki-NLP/opus-mt-en-hi",
    ("hi", "en"):  "Helsinki-NLP/opus-mt-hi-en",
    ("en", "ar"):  "Helsinki-NLP/opus-mt-en-ar",
    ("ar", "en"):  "Helsinki-NLP/opus-mt-ar-en",
    ("en", "zh"):  "Helsinki-NLP/opus-mt-en-zh",
    ("zh", "en"):  "Helsinki-NLP/opus-mt-zh-en",
    ("en", "pt"):  "Helsinki-NLP/opus-mt-en-ROMANCE",
    ("pt", "en"):  "Helsinki-NLP/opus-mt-ROMANCE-en",
    ("en", "it"):  "Helsinki-NLP/opus-mt-en-ROMANCE",
    ("it", "en"):  "Helsinki-NLP/opus-mt-ROMANCE-en",
    ("en", "nl"):  "Helsinki-NLP/opus-mt-en-nl",
    ("nl", "en"):  "Helsinki-NLP/opus-mt-nl-en",
    ("en", "ru"):  "Helsinki-NLP/opus-mt-en-ru",
    ("ru", "en"):  "Helsinki-NLP/opus-mt-ru-en",
    ("en", "jap"): "Helsinki-NLP/opus-mt-en-jap",
    ("jap", "en"): "Helsinki-NLP/opus-mt-jap-en",
    # Cross-lingual via English pivot
}

def get_supported_targets(src_code: str) -> list[str]:
    """Return language names that can be translated FROM src_code."""
    targets = []
    for (s, t) in MODEL_MAP:
        if s == src_code:
            for name, code in LANGUAGES.items():
                if code == t:
                    targets.append(name)
    return sorted(targets)


# ── Model loading (cached) ───────────────────────────────────────────────────

@lru_cache(maxsize=8)
def _load_model(model_name: str):
    """Load and cache a MarianMT model + tokenizer."""
    from transformers import MarianMTModel, MarianTokenizer
    print(f"[Backend] Loading model: {model_name} ...")
    tokenizer = MarianTokenizer.from_pretrained(model_name)
    model = MarianMTModel.from_pretrained(model_name)
    print(f"[Backend] ✅ Model loaded: {model_name}")
    return tokenizer, model


def translate(text: str, src_lang: str, tgt_lang: str) -> tuple[str, str]:
    """
    Translate text from src_lang to tgt_lang.

    Args:
        text:     Input text to translate.
        src_lang: Source language name (e.g. 'English').
        tgt_lang: Target language name (e.g. 'French').

    Returns:
        (translated_text, model_name_used)
    """
    text = text.strip()
    if not text:
        return "", ""

    src_code = LANGUAGES.get(src_lang)
    tgt_code = LANGUAGES.get(tgt_lang)

    if not src_code or not tgt_code:
        raise ValueError(f"Unknown language: {src_lang!r} or {tgt_lang!r}")

    if src_code == tgt_code:
        return text, "identity"

    # Direct model
    pair = (src_code, tgt_code)
    if pair in MODEL_MAP:
        model_name = MODEL_MAP[pair]
        tokenizer, model = _load_model(model_name)

        # Handle ROMANCE multi-target models
        if "ROMANCE" in model_name and tgt_code in ("fr", "es", "it", "pt"):
            prefix = f">>{tgt_code}<< "
            input_text = prefix + text
        else:
            input_text = text

        tokens = tokenizer([input_text], return_tensors="pt", padding=True, truncation=True, max_length=512)
        translated_ids = model.generate(**tokens, num_beams=4, max_length=512)
        result = tokenizer.decode(translated_ids[0], skip_special_tokens=True)
        return result, model_name

    # Pivot through English
    if src_code != "en" and tgt_code != "en":
        pivot_pair1 = (src_code, "en")
        pivot_pair2 = ("en", tgt_code)
        if pivot_pair1 in MODEL_MAP and pivot_pair2 in MODEL_MAP:
            en_text, _ = translate(text, src_lang, "English")
            final_text, model2 = translate(en_text, "English", tgt_lang)
            return final_text, f"{MODEL_MAP[pivot_pair1]} → {MODEL_MAP[pivot_pair2]}"

    raise ValueError(f"Translation pair not supported: {src_lang} → {tgt_lang}")


# ── Quick CLI test ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    test_cases = [
        ("Hello, how are you today?", "English", "French"),
        ("The weather is beautiful.", "English", "Spanish"),
        ("I love programming.", "English", "German"),
    ]
    for text, src, tgt in test_cases:
        result, model_used = translate(text, src, tgt)
        print(f"[{src}→{tgt}] {text!r}")
        print(f"         → {result!r}  (model: {model_used})\n")
