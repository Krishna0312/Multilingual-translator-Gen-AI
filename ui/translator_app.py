"""
translator_app.py
─────────────────
Multilingual Translator — Desktop UI
Built with tkinter + Helsinki-NLP Transformer models

Run:  python translator_app.py
"""

import tkinter as tk
from tkinter import ttk, messagebox, scrolledtext
import threading
import time
import json
import os

# ── Import backend (handles HuggingFace model loading) ──────────────────────
try:
    from translator_backend import translate, LANGUAGES, get_supported_targets
    BACKEND_AVAILABLE = True
except ImportError:
    BACKEND_AVAILABLE = False
    # Fallback stub so the UI still launches
    LANGUAGES = {
        "English": "en", "French": "fr", "Spanish": "es",
        "German": "de", "Hindi": "hi", "Arabic": "ar",
        "Chinese": "zh", "Portuguese": "pt", "Italian": "it",
        "Dutch": "nl", "Russian": "ru", "Japanese": "jap",
    }
    def translate(text, src, tgt):
        return f"[DEMO] Translation of: {text}", "demo-model"
    def get_supported_targets(code):
        return list(LANGUAGES.keys())


# ── Color Palette ────────────────────────────────────────────────────────────
COLORS = {
    "bg":           "#0f0f1a",
    "panel":        "#16162a",
    "card":         "#1e1e35",
    "border":       "#2a2a4a",
    "accent":       "#6c63ff",
    "accent2":      "#ff6584",
    "accent3":      "#43e8d8",
    "text":         "#e8e8f8",
    "text_dim":     "#8888aa",
    "text_bright":  "#ffffff",
    "success":      "#2ecc71",
    "warning":      "#f39c12",
    "entry_bg":     "#12122a",
    "entry_border": "#3a3a6a",
    "btn_hover":    "#7c73ff",
    "scrollbar":    "#2a2a5a",
}

FONT_TITLE  = ("Segoe UI", 22, "bold")
FONT_LABEL  = ("Segoe UI", 10, "bold")
FONT_BODY   = ("Segoe UI", 11)
FONT_MONO   = ("Consolas", 11)
FONT_SMALL  = ("Segoe UI", 9)
FONT_STATUS = ("Segoe UI", 9, "italic")


# ── History manager ──────────────────────────────────────────────────────────
HISTORY_FILE = os.path.join(os.path.dirname(__file__), ".translation_history.json")

def load_history():
    if os.path.exists(HISTORY_FILE):
        try:
            with open(HISTORY_FILE) as f:
                return json.load(f)
        except Exception:
            pass
    return []

def save_history(history):
    try:
        with open(HISTORY_FILE, "w") as f:
            json.dump(history[-50:], f, indent=2)  # keep last 50
    except Exception:
        pass


# ── Main Application ─────────────────────────────────────────────────────────
class TranslatorApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("🌐 Multilingual Transformer Translator")
        self.geometry("1100x750")
        self.minsize(900, 600)
        self.configure(bg=COLORS["bg"])

        self._history = load_history()
        self._is_translating = False
        self._char_count = tk.IntVar(value=0)

        self._setup_styles()
        self._build_ui()
        self._animate_title()
        self.protocol("WM_DELETE_WINDOW", self._on_close)

    # ── Styles ───────────────────────────────────────────────────────────────
    def _setup_styles(self):
        style = ttk.Style(self)
        style.theme_use("clam")

        style.configure("TCombobox",
            fieldbackground=COLORS["entry_bg"],
            background=COLORS["card"],
            foreground=COLORS["text"],
            selectbackground=COLORS["accent"],
            selectforeground=COLORS["text_bright"],
            arrowcolor=COLORS["accent3"],
            bordercolor=COLORS["entry_border"],
            lightcolor=COLORS["entry_border"],
            darkcolor=COLORS["entry_border"],
            padding=6,
            font=FONT_BODY,
        )
        style.map("TCombobox",
            fieldbackground=[("readonly", COLORS["entry_bg"])],
            background=[("readonly", COLORS["card"])],
        )
        style.configure("TFrame", background=COLORS["bg"])
        style.configure("Card.TFrame", background=COLORS["card"])

    # ── UI Build ─────────────────────────────────────────────────────────────
    def _build_ui(self):
        # ── Header ──────────────────────────────────────────────────────────
        header = tk.Frame(self, bg=COLORS["panel"], height=80)
        header.pack(fill="x", side="top")
        header.pack_propagate(False)

        # Decorative accent bar
        tk.Frame(header, bg=COLORS["accent"], height=3).pack(fill="x", side="top")

        hinner = tk.Frame(header, bg=COLORS["panel"])
        hinner.pack(fill="both", expand=True, padx=24, pady=0)

        self._title_lbl = tk.Label(hinner,
            text="🌐  MULTILINGUAL TRANSFORMER TRANSLATOR",
            font=("Segoe UI", 16, "bold"),
            bg=COLORS["panel"], fg=COLORS["accent3"])
        self._title_lbl.pack(side="left", pady=16)

        self._model_badge = tk.Label(hinner,
            text="✦ MarianMT · Helsinki-NLP",
            font=FONT_SMALL, bg=COLORS["panel"], fg=COLORS["accent"])
        self._model_badge.pack(side="right", pady=16)

        # ── Main content ─────────────────────────────────────────────────────
        main = tk.Frame(self, bg=COLORS["bg"])
        main.pack(fill="both", expand=True, padx=20, pady=12)

        # Left panel (input)
        left = tk.Frame(main, bg=COLORS["card"],
                        relief="flat", bd=0,
                        highlightbackground=COLORS["border"],
                        highlightthickness=1)
        left.pack(side="left", fill="both", expand=True, padx=(0, 10))

        # Right panel (output)
        right = tk.Frame(main, bg=COLORS["card"],
                         relief="flat", bd=0,
                         highlightbackground=COLORS["border"],
                         highlightthickness=1)
        right.pack(side="right", fill="both", expand=True, padx=(10, 0))

        self._build_input_panel(left)
        self._build_output_panel(right)

        # ── Bottom bar ───────────────────────────────────────────────────────
        self._build_bottom_bar()

    def _build_input_panel(self, parent):
        # Label row
        top = tk.Frame(parent, bg=COLORS["card"])
        top.pack(fill="x", padx=16, pady=(14, 6))

        tk.Label(top, text="SOURCE", font=FONT_LABEL,
                 bg=COLORS["card"], fg=COLORS["text_dim"]).pack(side="left")

        # Language selector
        lang_names = sorted(LANGUAGES.keys())
        self._src_var = tk.StringVar(value="English")
        self._src_drop = ttk.Combobox(top, textvariable=self._src_var,
                                       values=lang_names, state="readonly", width=16)
        self._src_drop.pack(side="right")
        self._src_drop.bind("<<ComboboxSelected>>", self._on_src_changed)

        # Char counter
        self._char_lbl = tk.Label(parent, text="0 / 2000 chars",
                                   font=FONT_SMALL,
                                   bg=COLORS["card"], fg=COLORS["text_dim"])
        self._char_lbl.pack(anchor="e", padx=16)

        # Text area
        self._input_text = scrolledtext.ScrolledText(
            parent,
            font=FONT_BODY,
            bg=COLORS["entry_bg"],
            fg=COLORS["text"],
            insertbackground=COLORS["accent3"],
            selectbackground=COLORS["accent"],
            relief="flat",
            borderwidth=0,
            wrap="word",
            height=14,
            padx=12, pady=10,
        )
        self._input_text.pack(fill="both", expand=True, padx=16, pady=(4, 8))
        self._input_text.bind("<KeyRelease>", self._on_input_changed)

        # Buttons row
        btn_row = tk.Frame(parent, bg=COLORS["card"])
        btn_row.pack(fill="x", padx=16, pady=(0, 14))

        self._clear_btn = self._make_button(btn_row, "✕  Clear", self._clear_input,
                                             color=COLORS["text_dim"], small=True)
        self._clear_btn.pack(side="left")

        self._paste_btn = self._make_button(btn_row, "⎘  Paste", self._paste_text,
                                             color=COLORS["accent3"], small=True)
        self._paste_btn.pack(side="left", padx=(8, 0))

        self._translate_btn = self._make_button(btn_row, "  Translate  ⟶",
                                                  self._start_translation,
                                                  color=COLORS["text_bright"],
                                                  bg=COLORS["accent"])
        self._translate_btn.pack(side="right")

    def _build_output_panel(self, parent):
        # Label row
        top = tk.Frame(parent, bg=COLORS["card"])
        top.pack(fill="x", padx=16, pady=(14, 6))

        tk.Label(top, text="TRANSLATION", font=FONT_LABEL,
                 bg=COLORS["card"], fg=COLORS["text_dim"]).pack(side="left")

        # Target language selector
        self._tgt_var = tk.StringVar(value="French")
        self._tgt_drop = ttk.Combobox(top, textvariable=self._tgt_var,
                                       values=sorted(LANGUAGES.keys()),
                                       state="readonly", width=16)
        self._tgt_drop.pack(side="right")

        # Swap button
        swap_row = tk.Frame(parent, bg=COLORS["card"])
        swap_row.pack(fill="x", padx=16)
        self._swap_btn = self._make_button(swap_row, "⇄  Swap Languages", self._swap_languages,
                                           color=COLORS["accent2"], small=True)
        self._swap_btn.pack(side="right")

        # Output text (read-only)
        self._output_text = scrolledtext.ScrolledText(
            parent,
            font=FONT_BODY,
            bg=COLORS["entry_bg"],
            fg=COLORS["accent3"],
            insertbackground=COLORS["accent3"],
            selectbackground=COLORS["accent"],
            relief="flat",
            borderwidth=0,
            wrap="word",
            height=14,
            padx=12, pady=10,
            state="disabled",
        )
        self._output_text.pack(fill="both", expand=True, padx=16, pady=(4, 8))

        # Model used label
        self._model_used_lbl = tk.Label(parent,
            text="Model: —", font=FONT_SMALL,
            bg=COLORS["card"], fg=COLORS["text_dim"])
        self._model_used_lbl.pack(anchor="w", padx=16)

        # Copy button
        btn_row = tk.Frame(parent, bg=COLORS["card"])
        btn_row.pack(fill="x", padx=16, pady=(4, 14))

        self._copy_btn = self._make_button(btn_row, "⎘  Copy Result", self._copy_result,
                                           color=COLORS["accent3"], small=True)
        self._copy_btn.pack(side="right")

        self._hist_btn = self._make_button(btn_row, "🕘  History", self._show_history,
                                           color=COLORS["text_dim"], small=True)
        self._hist_btn.pack(side="left")

    def _build_bottom_bar(self):
        bar = tk.Frame(self, bg=COLORS["panel"], height=32)
        bar.pack(fill="x", side="bottom")
        bar.pack_propagate(False)
        tk.Frame(bar, bg=COLORS["accent"], height=2).pack(fill="x", side="top")

        self._status_var = tk.StringVar(value="Ready · Select languages and enter text to translate")
        self._status_lbl = tk.Label(bar, textvariable=self._status_var,
                                     font=FONT_STATUS,
                                     bg=COLORS["panel"], fg=COLORS["text_dim"])
        self._status_lbl.pack(side="left", padx=16, pady=4)

        # Progress indicator (hidden by default)
        self._progress = ttk.Progressbar(bar, mode="indeterminate", length=120)
        self._progress.pack(side="right", padx=16, pady=6)
        self._progress.pack_forget()

    # ── Button factory ───────────────────────────────────────────────────────
    def _make_button(self, parent, text, command, color=None, bg=None, small=False):
        _bg = bg or COLORS["card"]
        _fg = color or COLORS["text"]
        _font = FONT_SMALL if small else FONT_BODY
        btn = tk.Button(parent, text=text, command=command,
                        bg=_bg, fg=_fg, activebackground=COLORS["btn_hover"],
                        activeforeground=COLORS["text_bright"],
                        font=_font, relief="flat", bd=0,
                        cursor="hand2", padx=12, pady=6,
                        highlightthickness=0)
        btn.bind("<Enter>", lambda e: btn.configure(bg=COLORS["btn_hover"] if bg else COLORS["border"]))
        btn.bind("<Leave>", lambda e: btn.configure(bg=_bg))
        return btn

    # ── Event handlers ───────────────────────────────────────────────────────
    def _on_src_changed(self, event=None):
        src = self._src_var.get()
        src_code = LANGUAGES.get(src, "en")
        targets = get_supported_targets(src_code)
        if not targets:
            targets = [k for k in LANGUAGES if k != src]
        self._tgt_drop.configure(values=sorted(targets))
        if self._tgt_var.get() not in targets:
            self._tgt_var.set(targets[0] if targets else "")

    def _on_input_changed(self, event=None):
        text = self._input_text.get("1.0", "end-1c")
        n = len(text)
        self._char_lbl.configure(
            text=f"{n} / 2000 chars",
            fg=COLORS["warning"] if n > 1800 else COLORS["text_dim"]
        )

    def _swap_languages(self):
        src, tgt = self._src_var.get(), self._tgt_var.get()
        # Swap text too
        input_text = self._input_text.get("1.0", "end-1c")
        output_text = self._output_text.get("1.0", "end-1c")
        self._src_var.set(tgt)
        self._tgt_var.set(src)
        self._set_input(output_text)
        self._set_output(input_text)

    def _clear_input(self):
        self._input_text.delete("1.0", "end")
        self._set_output("")
        self._on_input_changed()
        self._status_var.set("Cleared.")

    def _paste_text(self):
        try:
            text = self.clipboard_get()
            self._set_input(text)
        except tk.TclError:
            pass

    def _copy_result(self):
        result = self._output_text.get("1.0", "end-1c").strip()
        if result:
            self.clipboard_clear()
            self.clipboard_append(result)
            self._status_var.set("✅ Copied to clipboard!")
            self.after(2000, lambda: self._status_var.set("Ready"))

    def _set_input(self, text):
        self._input_text.delete("1.0", "end")
        self._input_text.insert("1.0", text)
        self._on_input_changed()

    def _set_output(self, text):
        self._output_text.configure(state="normal")
        self._output_text.delete("1.0", "end")
        if text:
            self._output_text.insert("1.0", text)
        self._output_text.configure(state="disabled")

    # ── Translation ───────────────────────────────────────────────────────────
    def _start_translation(self):
        if self._is_translating:
            return
        text = self._input_text.get("1.0", "end-1c").strip()
        if not text:
            messagebox.showwarning("Empty Input", "Please enter some text to translate.")
            return

        src = self._src_var.get()
        tgt = self._tgt_var.get()
        if src == tgt:
            messagebox.showinfo("Same Language", "Source and target languages are the same.")
            return

        if len(text) > 2000:
            messagebox.showwarning("Too Long", "Please limit input to 2000 characters.")
            return

        self._is_translating = True
        self._translate_btn.configure(text="  Translating…", state="disabled", bg=COLORS["border"])
        self._status_var.set(f"Translating {src} → {tgt} ...")
        self._progress.pack(side="right", padx=16, pady=6)
        self._progress.start(12)

        # Run in background thread to avoid freezing UI
        t = threading.Thread(target=self._do_translate, args=(text, src, tgt), daemon=True)
        t.start()

    def _do_translate(self, text, src, tgt):
        try:
            result, model_name = translate(text, src, tgt)
            self.after(0, self._on_translation_done, result, model_name, src, tgt, text)
        except Exception as e:
            self.after(0, self._on_translation_error, str(e))

    def _on_translation_done(self, result, model_name, src, tgt, original):
        self._set_output(result)
        short_model = model_name.split("/")[-1] if "/" in model_name else model_name
        self._model_used_lbl.configure(text=f"Model: {short_model}", fg=COLORS["accent"])
        self._status_var.set(f"✅ Translated {src} → {tgt}  ({len(result)} chars)")

        # Save to history
        self._history.append({
            "src": src, "tgt": tgt,
            "input": original[:120],
            "output": result[:120],
            "model": short_model
        })
        save_history(self._history)

        self._finish_translation()

    def _on_translation_error(self, error_msg):
        self._set_output(f"⚠ Translation error:\n\n{error_msg}\n\n"
                         "Make sure 'transformers' and 'sentencepiece' are installed:\n"
                         "  pip install transformers sentencepiece")
        self._status_var.set(f"⚠ Error: {error_msg[:60]}")
        self._finish_translation()

    def _finish_translation(self):
        self._is_translating = False
        self._translate_btn.configure(text="  Translate  ⟶", state="normal", bg=COLORS["accent"])
        self._progress.stop()
        self._progress.pack_forget()

    # ── History window ───────────────────────────────────────────────────────
    def _show_history(self):
        win = tk.Toplevel(self)
        win.title("Translation History")
        win.geometry("700x450")
        win.configure(bg=COLORS["bg"])

        tk.Label(win, text="Translation History",
                 font=FONT_TITLE, bg=COLORS["bg"], fg=COLORS["accent3"]).pack(pady=16)

        frame = tk.Frame(win, bg=COLORS["bg"])
        frame.pack(fill="both", expand=True, padx=16, pady=(0, 16))

        cols = ("src", "tgt", "input", "output", "model")
        tree = ttk.Treeview(frame, columns=cols, show="headings", height=14)
        for col, width, label in [
            ("src", 80, "From"), ("tgt", 80, "To"),
            ("input", 180, "Input"), ("output", 180, "Output"),
            ("model", 140, "Model")
        ]:
            tree.heading(col, text=label)
            tree.column(col, width=width)

        for entry in reversed(self._history[-30:]):
            tree.insert("", "end", values=(
                entry.get("src", ""), entry.get("tgt", ""),
                entry.get("input", "")[:40] + "…",
                entry.get("output", "")[:40] + "…",
                entry.get("model", ""),
            ))

        sb = ttk.Scrollbar(frame, orient="vertical", command=tree.yview)
        tree.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        tree.pack(side="left", fill="both", expand=True)

        def clear_history():
            self._history.clear()
            save_history(self._history)
            win.destroy()
        self._make_button(win, "🗑  Clear History", clear_history,
                          color=COLORS["accent2"], small=True).pack(pady=8)

    # ── Title animation ───────────────────────────────────────────────────────
    def _animate_title(self):
        colors = [COLORS["accent3"], COLORS["accent"], "#a0d8ef", COLORS["accent3"]]
        self._anim_idx = 0

        def cycle():
            if not self.winfo_exists():
                return
            self._title_lbl.configure(fg=colors[self._anim_idx % len(colors)])
            self._anim_idx += 1
            self.after(1800, cycle)

        self.after(1800, cycle)

    # ── Close ─────────────────────────────────────────────────────────────────
    def _on_close(self):
        save_history(self._history)
        self.destroy()


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    app = TranslatorApp()
    app.mainloop()
