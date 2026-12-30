import re
from typing import List

import pandas as pd

STOPWORDS = {
    "adalah", "yang", "dan", "dengan", "untuk", "pada", "dari", "ini", "itu", "ia", "sebagai",
    "saat", "atau", "juga", "bahwa", "akan", "tersebut", "oleh", "sudah", "dalam", "serta",
    "ke", "kepada", "di", "karena", "telah", "bagi", "maka", "jadi", "lain", "ada", "lebih",
    "satu", "dua", "tiga", "empat", "lima", "masih", "setiap", "tanpa", "sekitar", "menjadi",
    "menurut", "bisa", "mereka", "kita", "kami", "saya", "anda", "aku", "merupakan", "dapat",
    "menyatakan", "beberapa", "terjadi", "apabila", "setelah", "sebelum", "namun",
    "semua", "hanya", "bukan", "bagian", "sebuah", "sangat"
}

SUFFIXES = ["nya", "kan", "an", "i", "lah", "kah", "pun", "mu", "ku"]
NO_STEM = {"teknologi", "sains", "kampus", "universitas", "informasi", "olimpiade", "penelitian"}


def normalize_text(text: str) -> str:
    if pd.isna(text):
        return ""
    text = str(text).lower()
    text = text.replace("\u2019", "'").replace("\u201c", '"').replace("\u201d", '"')
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"[^\w\s]", " ", text, flags=re.UNICODE)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def simple_stemmer(token: str) -> str:
    if token in NO_STEM or len(token) <= 3:
        return token
    for suffix in SUFFIXES:
        if suffix == "i" and (token.endswith("logi") or token.endswith("nologi")):
            continue
        if token.endswith(suffix) and len(token) > len(suffix) + 2:
            token = token[:-len(suffix)]
            break
    return token


def tokenize(text: str) -> List[str]:
    text = normalize_text(text)
    return re.findall(r"\b\w+\b", text, flags=re.UNICODE)


def preprocess_text(text: str) -> str:
    tokens = []
    for token in tokenize(text):
        if len(token) <= 1 or token in STOPWORDS:
            continue
        token = simple_stemmer(token)
        if len(token) > 1:
            tokens.append(token)
    return " ".join(tokens)


def preprocess_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()
    result["content"] = result["content"].fillna("").astype(str).str.strip()
    result["title"] = result["title"].fillna("").astype(str).str.strip()
    result = result[result["content"] != ""].reset_index(drop=True)
    result = result.drop_duplicates(subset=["doc_id"], keep="first").reset_index(drop=True)
    result = result.drop_duplicates(subset=["content"], keep="first").reset_index(drop=True)
    result["processed_text"] = result.apply(
        lambda row: preprocess_text(f"{row.get('title', '')} {row.get('content', '')}"),
        axis=1,
    )
    result["embedding_text"] = result.apply(
        lambda row: f"{row.get('title', '')}. {row.get('content', '')}".strip(),
        axis=1,
    )
    return result


def build_snippet(content: str, query_terms: List[str], max_len: int = 240) -> str:
    text = str(content).strip()
    if len(text) <= max_len:
        return text
    lower_text = text.lower()
    positions = [lower_text.find(term.lower()) for term in query_terms if term and lower_text.find(term.lower()) != -1]
    if positions:
        start = max(0, min(positions) - 50)
        end = min(len(text), start + max_len)
        snippet = text[start:end].strip()
        if start > 0:
            snippet = "..." + snippet
        if end < len(text):
            snippet = snippet + "..."
        return snippet
    return text[:max_len].rstrip() + "..."
