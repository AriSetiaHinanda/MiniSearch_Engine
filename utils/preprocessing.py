"""
Pipeline pre-processing — dipindahkan 1:1 dari
Tugas_Lanjutan_Mini_Search_Engine.ipynb (Bagian 2):

    Text Cleaning -> Tokenisasi -> Stop-word Removal -> Stemming

Text Cleaning : case folding, hapus angka, hapus tanda baca, normalisasi spasi
Tokenisasi    : split spasi, buang token 1 karakter
Stop-word     : daftar stop-word bawaan Sastrawi
Stemming      : Sastrawi (algoritma Nazief-Adriani)
"""

import re
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory

_stemmer = None
_stop_words = None


def get_stemmer():
    global _stemmer
    if _stemmer is None:
        _stemmer = StemmerFactory().create_stemmer()
    return _stemmer


def get_stop_words():
    global _stop_words
    if _stop_words is None:
        _stop_words = set(StopWordRemoverFactory().get_stop_words())
    return _stop_words


def clean_text(text: str) -> str:
    """Case folding, hapus angka, hapus tanda baca, normalisasi spasi."""
    text = str(text).lower()
    text = re.sub(r"\d+", "", text)
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"_", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenize(text: str) -> list:
    """Split spasi, buang token dengan panjang <= 1 karakter."""
    tokens = text.split()
    return [t for t in tokens if len(t) > 1]


def remove_stopwords(tokens: list, stop_words: set = None) -> list:
    if stop_words is None:
        stop_words = get_stop_words()
    return [t for t in tokens if t not in stop_words]


def stem_tokens(tokens: list) -> list:
    stemmer = get_stemmer()
    return [stemmer.stem(t) for t in tokens]


def preprocess_text(text: str) -> list:
    """Pipeline lengkap: cleaning -> tokenisasi -> stopword -> stemming.
    Dipakai untuk dokumen maupun query (query melalui pipeline yang SAMA)."""
    cleaned = clean_text(text)
    tokens = tokenize(cleaned)
    tokens = remove_stopwords(tokens)
    tokens = stem_tokens(tokens)
    return tokens
