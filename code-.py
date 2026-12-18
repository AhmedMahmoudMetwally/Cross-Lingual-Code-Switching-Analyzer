import json
import math
import os
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import torch
import torch.nn as nn
from huggingface_hub import hf_hub_download
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# =============================================================================
# CONFIG
# =============================================================================
HF_REPO_ID = os.getenv("HF_REPO_ID", "")
CHECKPOINT_FILES = {
    "Model 1 · Scratch Transformer": {
        "lid": "checkpoints/scratch_lid_norm-full_char1_seed42.pt",
        "sent": "checkpoints/scratch_sent_norm-full_char1_seed42.pt",
    },
    "Model 2 · XLM-R Separate": {
        "lid": "checkpoints/xlmr_lid_norm-full_seed42.pt",
        "sent": "checkpoints/xlmr_sent_norm-full_seed42.pt",
    },
    "Model 3 · XLM-R Multitask": {
        "lid": "checkpoints/xlmr_lid+sent_norm-full_lam1.0_seed42.pt",
        "sent": None,  # Shared multitask checkpoint
    },
}

SAMPLES = {
    "Franco + Arabic": "el movie كانت gamda gedan بس النهاية شوية slow",
    "Egyptian + Arabizi": "انا 3ayez اروح السينما بكرة مع صحابي",
    "Mixed Social": "@ahmed shoft el video https://t.co/demo دا تحفة بجد",
    "MSA / Formal": "تقدم هذه الدراسة تحليلا شاملا لظاهرة التبديل اللغوي",
}

TAG_COLORS = {
    "lang1": ("#0284C7", "#E0F2FE"),
    "lang2": ("#7C3AED", "#EDE9FE"),
    "en":    ("#059669", "#D1FAE5"),
    "ne":    ("#D97706", "#FEF3C7"),
    "other": ("#475569", "#E2E8F0"),
}

# =============================================================================
# 1. NORMALIZATION & TOKENIZATION
# =============================================================================
ARABIC_RE = re.compile(r"[\u0600-\u06FF]")
DIACRITICS_RE = re.compile(r"[\u0617-\u061A\u064B-\u0652\u0670\u06D6-\u06ED]")
FRANCO_DIGIT_RE = re.compile(r"[2356789](?=[A-Za-z])")

ARABIZI_LEXICON = {
    "ana": "انا", "enta": "انت", "inta": "انت", "enti": "انتي", "inti": "انتي",
    "ehna": "احنا", "howa": "هو", "hya": "هي", "homa": "هما",
    "eh": "ايه", "eih": "ايه", "ezay": "ازاي", "ezzay": "ازاي", "feen": "فين",
    "leh": "ليه", "leeh": "ليه", "lesa": "لسه", "delwaty": "دلوقتي",
    "keda": "كده", "kda": "كده", "mesh": "مش", "msh": "مش", "mish": "مش",
    "aywa": "ايوه", "yarab": "يارب", "shokran": "شكرا", "tamam": "تمام",
    "3ayez": "عايز", "3ayz": "عايز", "3awez": "عايز", "3awza": "عايزة",
    "3ayza": "عايزة", "7aga": "حاجة", "haga": "حاجة", "7abibi": "حبيبي",
    "habibi": "حبيبي", "gamed": "جامد", "gamda": "جامدة", "gamil": "جميل",
    "gamila": "جميلة", "gedan": "جدا", "gdn": "جدا", "awy": "اوي", "awi": "اوي",
    "we7esh": "وحش", "wi7esh": "وحش", "7elw": "حلو", "7elwa": "حلوة",
    "helw": "حلو", "helwa": "حلوة", "mabsoot": "مبسوط", "mabsoota": "مبسوطة",
    "3ashan": "عشان", "3shan": "عشان", "5alas": "خلاص", "5ales": "خالص",
    "ya3ni": "يعني", "y3ni": "يعني", "bgd": "بجد", "begad": "بجد", "a7la": "احلى",
    "kteer": "كتير", "ktir": "كتير", "shoft": "شفت", "el": "ال",
}

_FR_DIGITS = {"2": "ء", "3": "ع", "5": "خ", "6": "ط", "7": "ح", "8": "غ", "9": "ق"}
_FR_DIGRAPHS = {"sh": "ش", "kh": "خ", "gh": "غ", "th": "ث", "ch": "تش"}
_FR_LONG = {"aa": "ا", "ee": "ي", "ii": "ي", "oo": "و", "uu": "و"}
_FR_CONS = {
    "b": "ب", "t": "ت", "g": "ج", "j": "ج", "d": "د", "r": "ر", "z": "ز",
    "s": "س", "f": "ف", "q": "ق", "k": "ك", "l": "ل", "m": "م", "n": "ن",
    "h": "ه", "w": "و", "y": "ي", "p": "ب", "v": "ف", "x": "كس", "c": "ك",
}


def transliterate_franco(word: str) -> str:
    w, out, i = word.lower(), [], 0
    while i < len(w):
        two = w[i:i + 2]
        if two in _FR_DIGRAPHS:
            out.append(_FR_DIGRAPHS[two]); i += 2
        elif two in _FR_LONG:
            out.append(_FR_LONG[two]); i += 2
        elif w[i] in _FR_DIGITS:
            out.append(_FR_DIGITS[w[i]]); i += 1
        elif w[i] in _FR_CONS:
            out.append(_FR_CONS[w[i]]); i += 1
        elif w[i] in "aeiou":
            if i == 0:
                out.append("ا")
            i += 1
        else:
            out.append(w[i]); i += 1
    return "".join(out) or word


def looks_franco(token: str) -> bool:
    if token.lower() in ARABIZI_LEXICON:
        return True
    return bool(re.fullmatch(r"[A-Za-z0-9']+", token) and FRANCO_DIGIT_RE.search(token))


def normalize_arabic(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = DIACRITICS_RE.sub("", text)
    for src, tgt in {"أ": "ا", "إ": "ا", "آ": "ا", "ى": "ي", "ـ": ""}.items():
        text = text.replace(src, tgt)
    return re.sub(r"\s+", " ", text).strip()


def protect_social_tokens(text: str) -> str:
    text = re.sub(r"https?://\S+|www\.\S+", "<URL>", text)
    text = re.sub(r"@\w+", "<USER>", text)
    return text


def collapse_elongation(token: str) -> str:
    return re.sub(r"(.)\1{2,}", r"\1\1", token)


def normalize_word(tok: str, norm: str = "full") -> str:
    if norm == "none" or tok in ("<URL>", "<USER>"):
        return tok
    out = tok
    if not ARABIC_RE.search(tok) and norm == "full":
        low = tok.lower()
        if low in ARABIZI_LEXICON:
            out = ARABIZI_LEXICON[low]
        elif looks_franco(tok):
            out = transliterate_franco(low)
    out = collapse_elongation(out)
    if ARABIC_RE.search(out):
        out = normalize_arabic(out)
    return out if out.strip() else tok


def simple_tokenize(text: str) -> list[str]:
    text = protect_social_tokens(str(text))
    toks = re.findall(r"<URL>|<USER>|\w+|[^\w\s]", text)
    return toks or ["."]


# =============================================================================
# 2. MODELS & SMART PREDICTOR
# =============================================================================
def make_scratch_collate(max_chars: int = 20):
    def collate(batch):
        B, T = len(batch), max(len(b["input_ids"]) for b in batch)
        ids = torch.zeros(B, T, dtype=torch.long)
        mask = torch.zeros(B, T, dtype=torch.long)
        chars = torch.zeros(B, T, max_chars, dtype=torch.long)
        for i, b in enumerate(batch):
            n = len(b["input_ids"])
            ids[i, :n] = torch.tensor(b["input_ids"]); mask[i, :n] = 1
            for j, cs in enumerate(b["char_ids"]):
                if cs:
                    chars[i, j, :len(cs)] = torch.tensor(cs)
        return {"input_ids": ids, "attention_mask": mask, "char_ids": chars}
    return collate


def make_hf_collate(pad_id: int):
    def collate(batch):
        B, T = len(batch), max(len(b["input_ids"]) for b in batch)
        ids = torch.full((B, T), pad_id, dtype=torch.long)
        mask = torch.zeros(B, T, dtype=torch.long)
        for i, b in enumerate(batch):
            n = len(b["input_ids"])
            ids[i, :n] = torch.tensor(b["input_ids"]); mask[i, :n] = 1
        return {"input_ids": ids, "attention_mask": mask}
    return collate


def _safe_word(tokenizer, w: str) -> str:
    return w if (bool(w.strip()) and len(tokenizer.tokenize(w)) > 0) else "_"


class ScaledDotProductAttention(nn.Module):
    def __init__(self, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

    def forward(self, q, k, v, mask=None):
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(q.size(-1))
        if mask is not None:
            scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
        weights = self.dropout(torch.softmax(scores, dim=-1))
        return torch.matmul(weights, v), weights


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads, dropout=0.1):
        super().__init__()
        self.d_model, self.num_heads, self.head_dim = d_model, num_heads, d_model // num_heads
        self.q_proj, self.k_proj = nn.Linear(d_model, d_model), nn.Linear(d_model, d_model)
        self.v_proj, self.out_proj = nn.Linear(d_model, d_model), nn.Linear(d_model, d_model)
        self.attention = ScaledDotProductAttention(dropout)

    def split_heads(self, x):
        b, t, _ = x.shape
        return x.view(b, t, self.num_heads, self.head_dim).transpose(1, 2)

    def combine_heads(self, x):
        b, _, t, _ = x.shape
        return x.transpose(1, 2).contiguous().view(b, t, self.d_model)

    def forward(self, query, key, value, mask=None):
        q = self.split_heads(self.q_proj(query))
        k = self.split_heads(self.k_proj(key))
        v = self.split_heads(self.v_proj(value))
        ctx, w = self.attention(q, k, v, mask)
        return self.out_proj(self.combine_heads(ctx)), w


class PositionwiseFeedForward(nn.Module):
    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(d_model, d_ff), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_ff, d_model)
        )

    def forward(self, x):
        return self.network(x)


class EncoderLayer(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super().__init__()
        self.attention = MultiHeadAttention(d_model, num_heads, dropout)
        self.ffn = PositionwiseFeedForward(d_model, d_ff, dropout)
        self.norm1, self.norm2 = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, src_mask=None):
        a, w = self.attention(x, x, x, src_mask)
        x = self.norm1(x + self.dropout(a))
        return self.norm2(x + self.dropout(self.ffn(x))), w


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=512, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pos = torch.arange(max_len).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        enc = torch.zeros(max_len, d_model)
        enc[:, 0::2] = torch.sin(pos * div)
        enc[:, 1::2] = torch.cos(pos * div[: d_model // 2])
        self.register_buffer("encoding", enc.unsqueeze(0))

    def forward(self, x):
        return self.dropout(x + self.encoding[:, : x.size(1)])


class CharCNNEncoder(nn.Module):
    def __init__(self, char_vocab_size, char_dim=32, out_channels=64, kernel_size=3, pad_idx=0):
        super().__init__()
        self.embedding = nn.Embedding(char_vocab_size, char_dim, padding_idx=pad_idx)
        self.conv = nn.Conv1d(char_dim, out_channels, kernel_size, padding=kernel_size // 2)

    def forward(self, char_ids):
        b, t, c = char_ids.shape
        x = self.embedding(char_ids.reshape(b * t, c)).transpose(1, 2)
        x = torch.relu(self.conv(x)).max(dim=-1).values
        return x.view(b, t, -1)


class ScratchEncoder(nn.Module):
    def __init__(self, vocab_size, d_model, num_heads, d_ff, num_layers, pad_idx=0,
                 dropout=0.1, max_len=256, char_vocab_size=None, char_dim=32, char_out=64):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_idx)
        self.char_cnn = CharCNNEncoder(char_vocab_size, char_dim, char_out) if char_vocab_size else None
        self.fuse = nn.Linear(d_model + char_out, d_model) if char_vocab_size else None
        self.position = PositionalEncoding(d_model, max_len, dropout)
        self.layers = nn.ModuleList([EncoderLayer(d_model, num_heads, d_ff, dropout) for _ in range(num_layers)])
        self.scale = math.sqrt(d_model)

    def forward(self, input_ids, attention_mask, char_ids=None):
        mask = attention_mask.bool()[:, None, None, :]
        x = self.embedding(input_ids) * self.scale
        if self.char_cnn is not None:
            x = self.fuse(torch.cat([x, self.char_cnn(char_ids)], dim=-1))
        x = self.position(x)
        maps = []
        for layer in self.layers:
            x, w = layer(x, mask)
            maps.append(w)
        return x, maps


class ScratchCodeSwitchModel(nn.Module):
    def __init__(self, vocab_size, n_lid, n_sent, d_model=128, num_heads=4, d_ff=256,
                 num_layers=2, dropout=0.1, char_vocab_size=None):
        super().__init__()
        self.encoder = ScratchEncoder(
            vocab_size, d_model, num_heads, d_ff, num_layers,
            dropout=dropout, char_vocab_size=char_vocab_size,
        )
        self.dropout = nn.Dropout(dropout)
        self.lid_head = nn.Linear(d_model, n_lid)
        self.sent_head = nn.Linear(d_model, n_sent)

    def forward(self, batch, task):
        h, _ = self.encoder(batch["input_ids"], batch["attention_mask"], batch.get("char_ids"))
        h = self.dropout(h)
        if task == "lid":
            return self.lid_head(h)
        m = batch["attention_mask"].unsqueeze(-1).to(h.dtype)
        return self.sent_head((h * m).sum(1) / m.sum(1).clamp(min=1.0))


class XLMRMultitask(nn.Module):
    def __init__(self, n_lid, n_sent, dropout=0.1, encoder=None):
        super().__init__()
        self.encoder = encoder
        hs = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.lid_head = nn.Linear(hs, n_lid)
        self.sent_head = nn.Linear(hs, n_sent)

    def forward(self, batch, task):
        h = self.dropout(
            self.encoder(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
            ).last_hidden_state
        )
        return self.lid_head(h) if task == "lid" else self.sent_head(h[:, 0])


class XLMRSingleTask(nn.Module):
    """Supports separate XLM-R checkpoints for either LID or Sentiment."""
    def __init__(self, n_labels, task="lid", dropout=0.1, encoder=None, head_name="classifier"):
        super().__init__()
        self.encoder = encoder
        self.task = task
        self.head_name = head_name
        hs = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        setattr(self, head_name, nn.Linear(hs, n_labels))

    def forward(self, batch, task=None):
        h = self.dropout(
            self.encoder(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
            ).last_hidden_state
        )
        head = getattr(self, self.head_name)
        return head(h) if self.task == "lid" else head(h[:, 0])


class Predictor:
    def __init__(self, ckpt_path, device=torch.device("cpu"), task_hint=None):
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        self.meta = ck["meta"]
        self.cfg = self.meta["cfg"]
        self.device = device
        self.norm_mode = self.cfg.get("norm", "full")
        self.lid_labels = self.meta["lid_labels"]
        self.sent_labels = self.meta["sent_labels"]
        state_dict = ck["state_dict"]

        if self.cfg["model"] == "scratch":
            self.arch_type = "scratch"
            self.vocab, self.cvocab = self.meta["vocab"], self.meta["cvocab"]
            self.model = ScratchCodeSwitchModel(
                len(self.vocab), len(self.lid_labels), len(self.sent_labels),
                self.cfg["d_model"], self.cfg["num_heads"], self.cfg["d_ff"],
                self.cfg["num_layers"], self.cfg["dropout"],
                len(self.cvocab) if self.cfg.get("use_char") else None,
            )
            self.model.load_state_dict(state_dict)
        else:
            from transformers import AutoConfig, AutoModel, AutoTokenizer
            xlmr_name = self.cfg["xlmr_name"]
            self.tok = AutoTokenizer.from_pretrained(xlmr_name)
            enc = AutoModel.from_config(AutoConfig.from_pretrained(xlmr_name), add_pooling_layer=False)

            keys = set(state_dict.keys())
            has_lid_head = any(k.startswith("lid_head.") for k in keys)
            has_sent_head = any(k.startswith("sent_head.") for k in keys)
            has_classifier = any(k.startswith("classifier.") for k in keys)

            if has_lid_head and has_sent_head:
                self.arch_type = "xlmr_multitask"
                self.model = XLMRMultitask(len(self.lid_labels), len(self.sent_labels), encoder=enc)
            elif has_classifier:
                inferred_task = task_hint or ("lid" if state_dict["classifier.weight"].shape[0] == len(self.lid_labels) else "sent")
                n_lbl = len(self.lid_labels) if inferred_task == "lid" else len(self.sent_labels)
                self.arch_type = f"xlmr_single_{inferred_task}"
                self.model = XLMRSingleTask(n_lbl, task=inferred_task, encoder=enc, head_name="classifier")
            elif has_lid_head:
                self.arch_type = "xlmr_single_lid"
                self.model = XLMRSingleTask(len(self.lid_labels), task="lid", encoder=enc, head_name="lid_head")
            elif has_sent_head:
                self.arch_type = "xlmr_single_sent"
                self.model = XLMRSingleTask(len(self.sent_labels), task="sent", encoder=enc, head_name="sent_head")
            else:
                self.arch_type = "xlmr_multitask"
                self.model = XLMRMultitask(len(self.lid_labels), len(self.sent_labels), encoder=enc)

            self.model.load_state_dict(state_dict, strict=True)

        self.model.to(device).eval()

    @torch.no_grad()
    def _logits(self, tokens, task):
        toks = [normalize_word(t, self.norm_mode) for t in tokens]
        if self.cfg["model"] == "scratch":
            item = {
                "input_ids": [self.vocab.get(w, 1) for w in toks][:128],
                "char_ids": [[self.cvocab.get(c, 1) for c in w[:20]] for w in toks][:128],
            }
            batch = make_scratch_collate()([item])
        else:
            safe = [_safe_word(self.tok, w) for w in toks]
            enc = self.tok([safe], is_split_into_words=True, truncation=True, max_length=256)
            first, prev = [], None
            for k, wid in enumerate(enc.word_ids(0)):
                if wid is not None and wid != prev:
                    first.append(k)
                prev = wid
            batch = make_hf_collate(self.tok.pad_token_id)([{"input_ids": enc["input_ids"][0]}])
            batch["first_idx"] = first

        b = {k: (v.to(self.device) if torch.is_tensor(v) else v) for k, v in batch.items()}
        out = self.model(b, task)
        if task == "lid":
            lg = out[0]
            if self.cfg["model"] != "scratch":
                lg = lg[batch["first_idx"]]
            return lg[:len(tokens)]
        return out[0]

    def predict_lid(self, tokens):
        lg = self._logits(tokens, "lid").argmax(-1).tolist()
        lg += [lg[-1] if lg else 0] * (len(tokens) - len(lg))
        return [self.lid_labels[i] for i in lg]

    def predict_sent(self, tokens):
        pr = torch.softmax(self._logits(tokens, "sent").float(), -1)
        i = int(pr.argmax())
        return self.sent_labels[i], {l: float(p) for l, p in zip(self.sent_labels, pr)}


class CodeSwitchAnalyzer:
    def __init__(self, lid_predictor, sent_predictor=None):
        self.lid = lid_predictor
        self.sent = sent_predictor or lid_predictor
        self.model_norm = getattr(lid_predictor, "norm_mode", "full")

    def analyze(self, text: str) -> dict:
        tokens = simple_tokenize(text)
        label, probs = self.sent.predict_sent(tokens)
        return {
            "tokens": tokens,
            "language_tags": self.lid.predict_lid(tokens),
            "model_normalized": [normalize_word(t, self.model_norm) for t in tokens],
            "display_normalized": [normalize_word(t, "full") for t in tokens],
            "model_norm_mode": self.model_norm,
            "sentiment": label,
            "sentiment_probs": probs,
            "is_demo": False,
        }


class DemoAnalyzer:
    """Clearly labeled heuristic preview used ONLY when .pt checkpoints are missing."""
    def __init__(self, bias: float = 0.0):
        self.bias = bias
        self.model_norm = "full"

    def analyze(self, text: str) -> dict:
        tokens = simple_tokenize(text)
        normed = [normalize_word(t, "full") for t in tokens]
        tags = []
        for idx, (t, n) in enumerate(zip(tokens, normed)):
            if t in ("<URL>", "<USER>") or re.fullmatch(r"[^\w\s]+", t):
                tags.append("other")
            elif idx > 0 and t.istitle() and ARABIC_RE.search(t) is None:
                tags.append("ne")
            elif looks_franco(t) or (ARABIC_RE.search(n) and not ARABIC_RE.search(t)):
                tags.append("lang2")
            else:
                tags.append("lang1")

        low = text.lower()
        pos_hits = sum(k in low for k in ("gamda", "gamed", "حلو", "تحفة", "جميل", "مبسوط", "7elw", "رائع"))
        neg_hits = sum(k in low for k in ("وحش", "سيء", "بطيء", "sad", "bad", "we7esh", "ممل"))
        raw = np.array([
            0.40 + 0.30 * pos_hits + self.bias,
            0.35 + 0.05 * (len(set(tags)) > 1),
            0.25 + 0.30 * neg_hits - self.bias * 0.5,
        ], dtype=float)
        probs = np.exp(raw) / np.exp(raw).sum()
        labels = ["Positive", "Neutral", "Negative"]
        best = int(np.argmax(probs))
        return {
            "tokens": tokens,
            "language_tags": tags,
            "model_normalized": normed,
            "display_normalized": normed,
            "model_norm_mode": "heuristic-demo",
            "sentiment": labels[best],
            "sentiment_probs": {lbl: float(p) for lbl, p in zip(labels, probs)},
            "is_demo": True,
        }


# =============================================================================
# 3. BILINGUAL DOCUMENTATION RAG (Arabic + English)
# =============================================================================
DOC_TEXT = """
## Overview / نظرة عامة
Cross-Lingual Code-Switching Analyzer (محلل التبديل اللغوي) processes social media text mixing Arabic, Egyptian dialect, Arabizi (Franco), and English. It performs token-level Language Identification (LID / تحديد لغة الكلمة), Franco/Arabic normalization (التطبيع), and sentiment analysis (تحليل المشاعر).

## Datasets / الداتاسيت والبيانات
- LID Dataset: LinCE benchmark (lid_msaea) covering MSA vs. Egyptian Arabic token tags (lang1, lang2, NE, other).
- Sentiment Dataset: ArSAS (Arabic Speech-Act and Sentiment Corpus of Tweets) with deduplicated stratified 80/10/10 splits.
(البيانات المستخدمة هي LinCE لتحديد اللغة و ArSAS لتحليل المشاعر).

## Model 1: Scratch Transformer / الموديل الأول
Built from scratch in PyTorch using custom MultiHeadAttention, EncoderLayer, PositionalEncoding, and optional CharCNNEncoder without nn.Transformer.
(الموديل الأول: ترانسفورمر مبني من الصفر باستخدام PyTorch).

## Model 2: Fine-tuned XLM-R Separate / الموديل الثاني
Uses FacebookAI/xlm-roberta-base as TWO separate fine-tuned models: one for LID (first sub-word tagging) and one for Sentiment (CLS classification).
(الموديل الثاني: نموذجان منفصلان من XLM-R، أحدهما لتحديد اللغة والآخر لتحليل المشاعر).

## Model 3: Multitask XLM-R / الموديل الثالث
Uses ONE shared XLM-R encoder with dual heads (LID and Sentiment) trained jointly via L_total = L_LID + lambda * L_sent with lambda in {0.5, 1.0, 2.0}.
(الموديل الثالث: نموذج متعدد المهام Multitask يشترك في Encoder واحد لتحديد اللغة والمشاعر معًا).

## Normalization / التطبيع وتحويل الفرانكو
Converts Franco/Arabizi (3ayez -> عايز, 7aga -> حاجة, gamda -> جامدة), normalizes Arabic variants (أ/إ/آ -> ا, ى -> ي), removes diacritics and tatweel, collapses elongation, and protects <URL> and <USER>.
"""


def chunk_markdown(text):
    chunks, title, lines = [], "General", []
    for line in text.splitlines():
        if line.startswith("## "):
            if lines:
                chunks.append({"title": title, "content": "\n".join(lines).strip()})
            title, lines = line.replace("## ", "").strip(), []
        elif line.strip():
            lines.append(line)
    if lines:
        chunks.append({"title": title, "content": "\n".join(lines).strip()})
    return chunks


class DocumentationRAG:
    """Bilingual TF-IDF using char_wb n-grams to handle Arabic morphology & English."""
    def __init__(self, doc_text, top_k=2):
        self.chunks = chunk_markdown(doc_text)
        corpus = [f"{c['title']} {c['content']}" for c in self.chunks]
        self.vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))
        self.mat = self.vec.fit_transform(corpus)
        self.top_k = top_k

    def answer(self, query):
        sims = cosine_similarity(self.vec.transform([query]), self.mat).flatten()
        idx = sims.argsort()[::-1][: self.top_k]
        hits = [
            {"title": self.chunks[i]["title"], "score": float(sims[i]), "content": self.chunks[i]["content"]}
            for i in idx if sims[i] > 0.04
        ]
        if not hits:
            return "لم أجد مقطعًا مطابقًا في التوثيق الحالي. جرّب السؤال عن: LinCE, ArSAS, Model 1, Model 2, Model 3, أو الفرانكو.", []
        body = "\n\n".join(f"**{h['title']}**\n{h['content']}" for h in hits)
        return body, hits


# =============================================================================
# 4. LAZY MODEL LOADING & UI HELPERS
# =============================================================================
def resolve_ckpt(local_path: str | None) -> str | None:
    if not local_path:
        return None
    if Path(local_path).exists():
        return local_path
    if HF_REPO_ID:
        try:
            return hf_hub_download(repo_id=HF_REPO_ID, filename=local_path)
        except Exception:
            return None
    return None


def model_available(model_name: str) -> bool:
    cfg = CHECKPOINT_FILES[model_name]
    lid_ok = resolve_ckpt(cfg["lid"]) is not None
    sent_ok = (cfg["sent"] is None) or (resolve_ckpt(cfg["sent"]) is not None)
    return lid_ok and sent_ok


@st.cache_resource(show_spinner="Loading model checkpoint...")
def load_single_model(model_name: str):
    cfg = CHECKPOINT_FILES[model_name]
    lid_path = resolve_ckpt(cfg["lid"])
    sent_path = resolve_ckpt(cfg["sent"]) if cfg["sent"] else None
    if lid_path and (cfg["sent"] is None or sent_path):
        device = torch.device("cpu")
        lid_pred = Predictor(lid_path, device, task_hint="lid")
        sent_pred = Predictor(sent_path, device, task_hint="sent") if sent_path else lid_pred
        return CodeSwitchAnalyzer(lid_pred, sent_pred), False

    bias_map = {
        "Model 1 · Scratch Transformer": -0.05,
        "Model 2 · XLM-R Separate": 0.05,
        "Model 3 · XLM-R Multitask": 0.10,
    }
    return DemoAnalyzer(bias=bias_map.get(model_name, 0.0)), True


def render_token_badges(tokens, tags, norms):
    html = ['<div class="token-wrap">']
    for tok, tag, norm in zip(tokens, tags, norms):
        bg, fg = TAG_COLORS.get(tag.lower(), ("#334155", "#F1F5F9"))
        html.append(
            f'<div class="token-pill" style="background:{bg};color:{fg};">'
            f'<span class="token-word">{tok}</span>'
            f'<span class="token-tag">{tag}</span>'
            f'<span class="token-norm">{norm}</span>'
            f'</div>'
        )
    html.append("</div>")
    st.markdown("".join(html), unsafe_allow_html=True)


def render_probs_chart(probs: dict, title: str = "Sentiment Probabilities"):
    labels = list(probs.keys())
    vals = [round(float(v) * 100, 2) for v in probs.values()]
    fig = go.Figure(
        go.Bar(x=vals, y=labels, orientation="h", text=[f"{v:.1f}%" for v in vals], textposition="outside")
    )
    fig.update_layout(
        title=title,
        xaxis=dict(range=[0, 110], title="Confidence (%)"),
        height=240,
        margin=dict(l=10, r=20, t=40, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    st.plotly_chart(fig, use_container_width=True)


# =============================================================================
# 5. APP LAYOUT
# =============================================================================
st.set_page_config(
    page_title="Code-Switching Analyzer Studio",
    page_icon="🌐",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
.hero-box {
    background: linear-gradient(135deg, rgba(14,165,233,0.16), rgba(124,58,237,0.16));
    border: 1px solid rgba(148,163,184,0.22);
    border-radius: 16px;
    padding: 20px 24px;
    margin-bottom: 16px;
}
.token-wrap {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    padding: 14px;
    border-radius: 14px;
    background: rgba(15,23,42,0.55);
    border: 1px solid rgba(148,163,184,0.18);
}
.token-pill {
    display: inline-flex;
    flex-direction: column;
    align-items: center;
    padding: 7px 11px;
    border-radius: 10px;
    border: 1px solid rgba(255,255,255,0.14);
    min-width: 68px;
}
.token-word { font-weight: 700; font-size: 0.96rem; }
.token-tag  { font-size: 0.72rem; opacity: 0.92; margin-top: 2px; }
.token-norm { font-size: 0.72rem; opacity: 0.75; }
.source-card {
    padding: 10px 14px;
    border-radius: 10px;
    background: rgba(30,41,59,0.65);
    border-left: 3px solid #0EA5E9;
    margin-bottom: 8px;
}
</style>
""", unsafe_allow_html=True)

rag = DocumentationRAG(DOC_TEXT, top_k=2)

with st.sidebar:
    st.header("Studio Controls")
    st.caption("Checkpoint Availability")
    for mname in CHECKPOINT_FILES:
        if model_available(mname):
            st.success(f"Ready: {mname}")
        else:
            st.warning(f"Missing `.pt`: {mname}")
    st.divider()
    st.markdown("**LID Tag Legend**")
    st.markdown("🟦 `lang1` · 🟪 `lang2` · 🟩 `en` · 🟨 `ne` · ⬜ `other`")
    st.caption("Set `HF_REPO_ID` in Streamlit Secrets to auto-download `.pt` files.")

st.markdown("""
<div class="hero-box">
  <h2 style="margin:0;">Cross-Lingual Code-Switching Analyzer</h2>
  <p style="margin:6px 0 0 0;opacity:0.85;">
    Lazy-loaded Models (Scratch / XLM-R Separate / XLM-R Multitask) · Franco Normalization · Bilingual RAG
  </p>
</div>
""", unsafe_allow_html=True)

tab1, tab2, tab3 = st.tabs([
    "Single Model Studio",
    "Compare Models",
    "Documentation RAG (AR / EN)",
])

with tab1:
    if "active_text" not in st.session_state:
        st.session_state.active_text = SAMPLES["Franco + Arabic"]

    st.caption("Quick samples:")
    cols = st.columns(len(SAMPLES))
    for col, (label, sample_txt) in zip(cols, SAMPLES.items()):
        if col.button(label, use_container_width=True):
            st.session_state.active_text = sample_txt

    text_in = st.text_area("Input text", key="active_text", height=95)
    uploaded = st.file_uploader("Or load first non-empty line from `.txt`", type=["txt"])
    if uploaded is not None:
        lines = [ln.strip() for ln in uploaded.getvalue().decode("utf-8").splitlines() if ln.strip()]
        if lines:
            text_in = lines[0]

    c_sel, c_btn = st.columns([3, 1])
    model_name = c_sel.selectbox("Model (lazy-loaded on click)", list(CHECKPOINT_FILES.keys()))
    run_btn = c_btn.button("Analyze Text", type="primary", use_container_width=True)

    if run_btn:
        analyzer, is_demo = load_single_model(model_name)
        if is_demo:
            st.warning(
                "تنبيه: هذه النتيجة من **Heuristic Preview Mode** لعدم توفر ملفات `.pt` لهذا الموديل، وليست تقييمًا لنموذج مدرب."
            )

        res = analyzer.analyze(text_in)
        switch_cnt = sum(1 for t in res["language_tags"] if t.lower() in ("lang1", "lang2"))
        unique_langs = len({t.lower() for t in res["language_tags"] if t.lower() != "other"})
        top_conf = max(res["sentiment_probs"].values())

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Sentiment", res["sentiment"])
        k2.metric("Confidence", f"{top_conf * 100:.1f}%")
        k3.metric("Tokens", len(res["tokens"]))
        k4.metric("Language Mix", f"{unique_langs} tags ({switch_cnt} toks)")

        st.subheader("Interactive Token Map")
        render_token_badges(res["tokens"], res["language_tags"], res["model_normalized"])

        left, right = st.columns([1.2, 1])
        with left:
            st.subheader("Token Breakdown")
            df_data = {
                "Token": res["tokens"],
                "Tag": res["language_tags"],
                f"Model Norm ({res['model_norm_mode']})": res["model_normalized"],
            }
            if res["model_normalized"] != res["display_normalized"]:
                df_data["Display Norm (full)"] = res["display_normalized"]
            df = pd.DataFrame(df_data)
            st.dataframe(df, use_container_width=True, hide_index=True)
        with right:
            render_probs_chart(res["sentiment_probs"])

        dl1, dl2 = st.columns(2)
        dl1.download_button(
            "Download CSV",
            df.to_csv(index=False).encode("utf-8"),
            file_name="analysis_tokens.csv",
            mime="text/csv",
            use_container_width=True,
        )
        dl2.download_button(
            "Download JSON",
            json.dumps(res, ensure_ascii=False, indent=2).encode("utf-8"),
            file_name="analysis_result.json",
            mime="application/json",
            use_container_width=True,
        )

with tab2:
    cmp_text = st.text_area("Text to compare", value=SAMPLES["Egyptian + Arabizi"], height=90)
    selected_models = st.multiselect(
        "Select models to compare (load only what you need to save RAM)",
        list(CHECKPOINT_FILES.keys()),
        default=list(CHECKPOINT_FILES.keys()),
    )
    if st.button("Run Comparison", type="primary") and selected_models:
        rows, chart_data, any_demo = [], {}, False
        for mname in selected_models:
            an, is_demo = load_single_model(mname)
            any_demo = any_demo or is_demo
            r = an.analyze(cmp_text)
            chart_data[mname] = r["sentiment_probs"]
            rows.append({
                "Model": mname + (" [DEMO]" if is_demo else " [LIVE]"),
                "Sentiment": r["sentiment"],
                "Top Confidence": f"{max(r['sentiment_probs'].values()) * 100:.1f}%",
                "Tagged Tokens": " ".join(f"{t}[{l}]" for t, l in zip(r["tokens"], r["language_tags"])),
                "Model Norm": " ".join(r["model_normalized"]),
            })

        if any_demo:
            st.warning("بعض أو كل النماذج المعروضة تعمل في **Heuristic Preview Mode** (`[DEMO]`) لعدم توفر ملفات `.pt`.")

        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        labels = list(next(iter(chart_data.values())).keys())
        fig = go.Figure()
        for mname, probs in chart_data.items():
            fig.add_trace(go.Bar(name=mname, x=labels, y=[round(probs[k] * 100, 2) for k in labels]))
        fig.update_layout(
            barmode="group",
            yaxis=dict(range=[0, 105], title="Probability (%)"),
            height=320,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig, use_container_width=True)

with tab3:
    if "rag_messages" not in st.session_state:
        st.session_state.rag_messages = [
            {
                "role": "assistant",
                "content": "اسألني بالعربي أو الإنجليزي عن الموديلات الـ 3، الداتاسيت (LinCE / ArSAS)، أو الـ normalization.",
                "hits": [],
            }
        ]

    for msg in st.session_state.rag_messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            for h in msg.get("hits", []):
                st.markdown(
                    f'<div class="source-card"><b>{h["title"]}</b> · similarity: <code>{h["score"]:.3f}</code></div>',
                    unsafe_allow_html=True,
                )

    prompt = st.chat_input("اكتب سؤالك بالعربي أو الإنجليزي...")
    if prompt:
        st.session_state.rag_messages.append({"role": "user", "content": prompt, "hits": []})
        ans, hits = rag.answer(prompt)
        st.session_state.rag_messages.append({"role": "assistant", "content": ans, "hits": hits})
        st.rerun()
