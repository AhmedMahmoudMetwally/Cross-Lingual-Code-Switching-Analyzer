import math
import os
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn
from huggingface_hub import hf_hub_download
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# =============================================================================
# CONFIG: عدّل اسم الـ Hugging Face Repo بتاعك لو رفعت الـ checkpoints عليه
# =============================================================================
HF_REPO_ID = os.getenv("HF_REPO_ID", "")  # مثال: "AhmedMahmoudMetwally/cs-checkpoints"
CHECKPOINT_FILES = {
    "Model 1 (Scratch Transformer)": (
        "checkpoints/scratch_lid_norm-full_char1_seed42.pt",
        "checkpoints/scratch_sent_norm-full_char1_seed42.pt",
    ),
    "Model 2 (XLM-R Separate)": (
        "checkpoints/xlmr_lid_norm-full_seed42.pt",
        "checkpoints/xlmr_sent_norm-full_seed42.pt",
    ),
    "Model 3 (XLM-R Multitask)": (
        "checkpoints/xlmr_lid+sent_norm-full_lam1.0_seed42.pt",
        None,
    ),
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
    "kteer": "كتير", "ktir": "كتير",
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
# 2. MODELS & INFERENCE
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
    def __init__(self, model_name, n_lid, n_sent, dropout=0.1, encoder=None):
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


class Predictor:
    def __init__(self, ckpt_path, device=torch.device("cpu")):
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        self.meta, self.cfg, self.device = ck["meta"], ck["meta"]["cfg"], device
        self.lid_labels, self.sent_labels = self.meta["lid_labels"], self.meta["sent_labels"]
        if self.cfg["model"] == "scratch":
            self.vocab, self.cvocab = self.meta["vocab"], self.meta["cvocab"]
            self.model = ScratchCodeSwitchModel(
                len(self.vocab), len(self.lid_labels), len(self.sent_labels),
                self.cfg["d_model"], self.cfg["num_heads"], self.cfg["d_ff"],
                self.cfg["num_layers"], self.cfg["dropout"],
                len(self.cvocab) if self.cfg["use_char"] else None,
            )
        else:
            from transformers import AutoConfig, AutoModel, AutoTokenizer
            self.tok = AutoTokenizer.from_pretrained(self.cfg["xlmr_name"])
            enc = AutoModel.from_config(AutoConfig.from_pretrained(self.cfg["xlmr_name"]), add_pooling_layer=False)
            self.model = XLMRMultitask(self.cfg["xlmr_name"], len(self.lid_labels), len(self.sent_labels), encoder=enc)
        self.model.load_state_dict(ck["state_dict"])
        self.model.to(device).eval()

    @torch.no_grad()
    def _logits(self, tokens, task):
        toks = [normalize_word(t, self.cfg["norm"]) for t in tokens]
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
            if self.cfg["model"] == "xlmr":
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
        self.lid, self.sent = lid_predictor, sent_predictor or lid_predictor

    def analyze(self, text: str) -> dict:
        tokens = simple_tokenize(text)
        label, probs = self.sent.predict_sent(tokens)
        return {
            "tokens": tokens,
            "language_tags": self.lid.predict_lid(tokens),
            "normalized": [normalize_word(t, "full") for t in tokens],
            "sentiment": label,
            "sentiment_probs": probs,
        }


# =============================================================================
# 3. DOCUMENTATION RAG CHATBOT
# =============================================================================
DOC_TEXT = """# Cross-Lingual Code-Switching Analyzer — Documentation

## Overview
The Cross-Lingual Code-Switching Analyzer processes social media text mixing Arabic, Egyptian dialect, Arabizi (Franco), and English. It performs three tasks:
1. Word-level Language Identification (LID): tags each token with its language label.
2. Script and Variant Normalization: converts Franco/Arabizi (e.g., 3ayez -> عايز, 7aga -> حاجة, gamda -> جامدة), normalizes Arabic orthographic variants (أ/إ/آ -> ا, ى -> ي), removes diacritics and tatweel, collapses elongation, and protects URLs (<URL>) and mentions (<USER>).
3. Downstream Sentiment Analysis: predicts the overall sentiment of the mixed-language text.

## Datasets
- Language Identification: LinCE benchmark (lid_msaea), which covers MSA vs. Egyptian Arabic token-level tags (lang1, lang2, NE, other, etc.).
- Sentiment Analysis: ArSAS (Arabic Speech-Act and Sentiment Corpus of Tweets), deduplicated before stratified 80/10/10 splitting.

## Model 1: Scratch Transformer Encoder
Built from scratch in PyTorch without using nn.Transformer, nn.TransformerEncoder, nn.TransformerDecoder, or nn.MultiheadAttention. Implements ScaledDotProductAttention, MultiHeadAttention, PositionwiseFeedForward, EncoderLayer, PositionalEncoding, and an optional CharCNNEncoder.

## Model 2: Fine-tuned XLM-R (Separate Models)
Uses FacebookAI/xlm-roberta-base with separate fine-tuned models for LID (token-level classification, label placed on first sub-word only, rest masked with -100) and Sentiment (CLS head).

## Model 3: Multitask XLM-R (Shared Encoder)
Uses one shared XLM-R encoder with two heads (LID and Sentiment) trained jointly using combined loss: L_total = L_LID + lambda * L_sent, with lambda swept across {0.5, 1.0, 2.0}.
"""


def chunk_markdown(text):
    chunks, current_title, current_lines = [], "General", []
    for line in text.splitlines():
        if line.startswith("## "):
            if current_lines:
                chunks.append({"title": current_title, "content": "\n".join(current_lines).strip()})
            current_title, current_lines = line.replace("## ", "").strip(), []
        elif line.strip():
            current_lines.append(line)
    if current_lines:
        chunks.append({"title": current_title, "content": "\n".join(current_lines).strip()})
    return chunks


class DocumentationRAG:
    def __init__(self, doc_text, top_k=2):
        self.chunks = chunk_markdown(doc_text)
        self.corpus = [f"{c['title']}: {c['content']}" for c in self.chunks]
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2))
        self.matrix = self.vectorizer.fit_transform(self.corpus)
        self.top_k = top_k

    def answer(self, query):
        q_vec = self.vectorizer.transform([query])
        sims = cosine_similarity(q_vec, self.matrix).flatten()
        top_idx = sims.argsort()[::-1][: self.top_k]
        results = [
            {"title": self.chunks[i]["title"], "score": float(sims[i]), "content": self.chunks[i]["content"]}
            for i in top_idx if sims[i] > 0
        ]
        if not results:
            return "No relevant information was found in the documentation.", []
        answer_md = "\n\n".join(f"**[{r['title']}]**\n{r['content']}" for r in results)
        sources = [f"- {r['title']} (similarity={r['score']:.3f})" for r in results]
        return answer_md, sources


# =============================================================================
# 4. STREAMLIT UI & MODEL LOADING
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


@st.cache_resource
def load_analyzers():
    device = torch.device("cpu")
    loaded = {}
    for name, (lid_p, sent_p) in CHECKPOINT_FILES.items():
        lid_path = resolve_ckpt(lid_p)
        sent_path = resolve_ckpt(sent_p) if sent_p else None
        if lid_path and (sent_p is None or sent_path):
            lid_pred = Predictor(lid_path, device)
            sent_pred = Predictor(sent_path, device) if sent_path else lid_pred
            loaded[name] = CodeSwitchAnalyzer(lid_pred, sent_pred)
    return loaded


st.set_page_config(page_title="Cross-Lingual Code-Switching Analyzer", layout="wide")
st.title("Cross-Lingual Code-Switching Analyzer (Option 1)")

analyzers = load_analyzers()
rag = DocumentationRAG(DOC_TEXT, top_k=2)

if not analyzers:
    st.warning(
        "لم يتم العثور على ملفات checkpoints (`.pt`). "
        "ارفعها داخل مجلد `checkpoints/` أو عرّف متغير `HF_REPO_ID` في Secrets على Streamlit Cloud."
    )

tab1, tab2, tab3 = st.tabs([
    "1. Single Model Analysis",
    "2. Compare All 3 Models",
    "3. Documentation RAG Chatbot",
])

with tab1:
    text_in = st.text_area("Input Text", value="el movie كانت gamda gedan", height=100)
    file_in = st.file_uploader("Or upload .txt file", type=["txt"])
    if file_in is not None:
        lines = [ln.strip() for ln in file_in.getvalue().decode("utf-8").splitlines() if ln.strip()]
        if lines:
            text_in = lines[0]

    if analyzers:
        model_name = st.selectbox("Select Model", list(analyzers.keys()))
        if st.button("Analyze", type="primary"):
            r = analyzers[model_name].analyze(text_in)
            df = pd.DataFrame({
                "Token": r["tokens"],
                "Language Tag": r["language_tags"],
                "Normalized": r["normalized"],
            })
            st.dataframe(df, use_container_width=True)
            st.metric("Predicted Sentiment", r["sentiment"])
            st.json({k: round(float(v), 4) for k, v in r["sentiment_probs"].items()})

with tab2:
    cmp_in = st.text_area("Input Text for Comparison", value="انا 3ayez اروح السينما بكرة", height=100)
    if analyzers and st.button("Compare Models", type="primary"):
        sent_rows, tok_rows = [], []
        for mname, an in analyzers.items():
            r = an.analyze(cmp_in)
            sent_rows.append({
                "Model": mname,
                "Sentiment": r["sentiment"],
                "Confidence": round(float(max(r["sentiment_probs"].values())), 4),
            })
            tok_rows.append({
                "Model": mname,
                "Tagged Output": " ".join(f"{t}/{l}" for t, l in zip(r["tokens"], r["language_tags"])),
                "Normalized Text": " ".join(r["normalized"]),
            })
        st.subheader("Sentiment Comparison")
        st.dataframe(pd.DataFrame(sent_rows), use_container_width=True)
        st.subheader("Token & Normalization Comparison")
        st.dataframe(pd.DataFrame(tok_rows), use_container_width=True)

with tab3:
    q_in = st.text_input(
        "Ask about the app, models, datasets, or ablations",
        value="What is the difference between Model 2 and Model 3?",
    )
    if st.button("Ask Chatbot", type="primary"):
        ans, sources = rag.answer(q_in)
        st.markdown(ans)
        if sources:
            st.markdown("**Retrieved Documentation Chunks:**\n" + "\n".join(sources))