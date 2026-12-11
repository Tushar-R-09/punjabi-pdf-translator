#!/usr/bin/env python3
"""Translate a Punjabi (Gurmukhi) PDF into Hindi and/or English while preserving layout.

Uses:
- PyMuPDF (fitz) for layout-aware text extraction, graphics-safe redaction, and
  HarfBuzz-shaped HTML box rendering.
- Meta's open-source NLLB-200 (`facebook/nllb-200-distilled-600M`, pan_Guru ->
  hin_Deva / eng_Latn) for translating Punjabi prose, headers, labels, and tables.
- Rule-based phonetic Gurmukhi transliteration (Devanagari for Hindi, Romanized
  English for English) for personal names in structured fields so proper nouns
  are never distorted by literal machine translation.
"""

from __future__ import annotations

import argparse
import html
import json
import os
import re
import time
from pathlib import Path
from typing import Any

# Avoid huggingface-hub Xet stall on some macOS environments.
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import pymupdf
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

GURMUKHI_RE = re.compile(r"[\u0A00-\u0A7F]")
DUP_GURMUKHI_MARKS_RE = re.compile(r"([\u0A70\u0A71\u0A02\u0A01\u0A3C])\1+")
DUP_DEVANAGARI_MARKS_RE = re.compile(r"([\u0901\u0902\u0903\u093C])\1+")

GURMUKHI_DIGITS = str.maketrans("੦੧੨੩੪੫੬੭੮੯", "0123456789")

# Phonetic Gurmukhi -> Devanagari tables for proper nouns.
CONSONANTS = {
    "ਕ": "क", "ਖ": "ख", "ਗ": "ग", "ਘ": "घ", "ਙ": "ङ",
    "ਚ": "च", "ਛ": "छ", "ਜ": "ज", "ਝ": "झ", "ਞ": "ञ",
    "ਟ": "ट", "ਠ": "ठ", "ਡ": "ड", "ਢ": "ढ", "ਣ": "ण",
    "ਤ": "त", "ਥ": "थ", "ਦ": "द", "ਧ": "ध", "ਨ": "न",
    "ਪ": "प", "ਫ": "फ", "ਬ": "ब", "ਭ": "भ", "ਮ": "म",
    "ਯ": "य", "ਰ": "र", "ਲ": "ल", "ਵ": "व", "ੜ": "ड़",
    "ਸ਼": "श", "ਖ਼": "ख़", "ਗ਼": "ग़", "ਜ਼": "ज़", "ਫ਼": "फ़", "ਲ਼": "ळ",
    "ਸ": "स", "ਹ": "ह",
}
UNASPIRATED_PAIR = {
    "ख": "क", "घ": "ग", "छ": "च", "झ": "ज",
    "ठ": "ट", "ढ": "ड", "थ": "त", "ध": "द",
    "फ": "प", "भ": "ब",
}
INDEP_VOWELS = {
    "ਅ": "अ", "ਆ": "आ", "ਇ": "इ", "ਈ": "ई", "ਉ": "उ",
    "ਊ": "ऊ", "ਏ": "ए", "ਐ": "ऐ", "ਓ": "ओ", "ਔ": "औ",
}
MATRAS = {
    "ਾ": "ा", "ਿ": "ि", "ੀ": "ी", "ੁ": "ु", "ੂ": "ू",
    "ੇ": "े", "ੈ": "ै", "ੋ": "ो", "ੌ": "ौ",
    "੍": "्", "ੰ": "ं", "ਂ": "ं", "ਁ": "ँ", "ਃ": "ः",
}

# Phonetic Gurmukhi -> Romanized English tables for proper nouns.
EN_CONSONANTS = {
    "ਕ": "k", "ਖ": "kh", "ਗ": "g", "ਘ": "gh", "ਙ": "ng",
    "ਚ": "ch", "ਛ": "chh", "ਜ": "j", "ਝ": "jh", "ਞ": "ny",
    "ਟ": "t", "ਠ": "th", "ਡ": "d", "ਢ": "dh", "ਣ": "n",
    "ਤ": "t", "ਥ": "th", "ਦ": "d", "ਧ": "dh", "ਨ": "n",
    "ਪ": "p", "ਫ": "ph", "ਬ": "b", "ਭ": "bh", "ਮ": "m",
    "ਯ": "y", "ਰ": "r", "ਲ": "l", "ਵ": "v", "ੜ": "r",
    "ਸ਼": "sh", "ਖ਼": "kh", "ਗ਼": "g", "ਜ਼": "z", "ਫ਼": "f", "ਲ਼": "l",
    "ਸ": "s", "ਹ": "h",
}
EN_INDEP_VOWELS = {
    "ਅ": "a", "ਆ": "a", "ਇ": "i", "ਈ": "ee", "ਉ": "u",
    "ਊ": "oo", "ਏ": "e", "ਐ": "ai", "ਓ": "o", "ਔ": "au",
}
EN_MATRAS = {
    "ਾ": "a", "ਿ": "i", "ੀ": "ee", "ੁ": "u", "ੂ": "oo",
    "ੇ": "e", "ੈ": "ai", "ੋ": "o", "ੌ": "au",
}

# Structured voter-card / electoral-roll field prefixes mapped by target language.
VOTER_NAME_PREFIXES: list[tuple[re.Pattern[str], dict[str, str]]] = [
    (re.compile(r"^\s*ਨਾਮ\s*:\s*(.*)$"), {"hi": "नाम : ", "en": "Name : "}),
    (re.compile(r"^\s*ਪਿਤਾ\s+ਦਾ\s+ਨਾਮ\s*:\s*(.*)$"), {"hi": "पिता का नाम: ", "en": "Father Name: "}),
    (re.compile(r"^\s*ਪਤੀ\s+ਦਾ\s+ਨਾਮ\s*:\s*(.*)$"), {"hi": "पति का नाम: ", "en": "Husband Name: "}),
    (re.compile(r"^\s*ਮਾਤਾ\s+ਦਾ\s+ਨਾਮ\s*:\s*(.*)$"), {"hi": "माता का नाम: ", "en": "Mother Name: "}),
    (re.compile(r"^\s*ਹੋਰ\s*:\s*(.*)$"), {"hi": "अन्य: ", "en": "Other: "}),
]

AGE_GENDER_RE = re.compile(r"^\s*ਉਮਰ\s*:\s*([0-9੦-੯]+)\s+ਲਿੰਗ\s*:\s*(.+?)\s*$")
HOUSE_NO_RE = re.compile(r"^\s*ਮਕਾਨ\s+ਨੰ\.?\s*:\s*(.*)$")
PAGE_FOOTER_RE = re.compile(r"^\s*ਕੁੱਲ\s+ਪੰਨੇ\s+([0-9੦-੯]+)\s*-\s*ਪੰਨਾ\s+([0-9੦-੯]+)\s*$")

GENDER_MAP: dict[str, dict[str, str]] = {
    "hi": {"ਪੁਰਸ਼": "पुरुष", "ਇਸਤਰੀ": "महिला", "ਤੀਜਾ ਲਿੰਗ": "तृतीय लिंग", "ਹੋਰ": "अन्य"},
    "en": {"ਪੁਰਸ਼": "Male", "ਇਸਤਰੀ": "Female", "ਤੀਜਾ ਲਿੰਗ": "Third Gender", "ਹੋਰ": "Other"},
}

LANG_CONFIG: dict[str, dict[str, Any]] = {
    "hi": {
        "nllb_code": "hin_Deva",
        "suffix": "hindi",
        "house_prefix": "मकान सं. : ",
        "age_fmt": "आयु : {age} लिंग : {gender}",
        "footer_fmt": "कुल पृष्ठ {tot} - पृष्ठ {cur}",
    },
    "en": {
        "nllb_code": "eng_Latn",
        "suffix": "english",
        "house_prefix": "House No. : ",
        "age_fmt": "Age : {age} Gender : {gender}",
        "footer_fmt": "Total Pages {tot} - Page {cur}",
    },
}

POST_REPLACEMENTS: dict[str, list[tuple[re.Pattern[str], str]]] = {
    "hi": [
        (re.compile(r"([\u0900-\u097F])\s*ः\s*"), r"\1 : "),
        (re.compile(r"चयनकर्ता पंजीकरण अधिकारी"), "निर्वाचक रजिस्ट्रीकरण अधिकारी"),
        (re.compile(r"विशेष सर्वेक्षण सुधार"), "विशेष संक्षिप्त पुनरीक्षण"),
        (re.compile(r"विशेष सरसरी सुधार"), "विशेष संक्षिप्त पुनरीक्षण"),
        (re.compile(r"विशेष गहन सुधार"), "विशेष गहन पुनरीक्षण"),
        (re.compile(r"प्रकाशन की तारीख"), "प्रकाशन की तिथि"),
        (re.compile(r"प्रकाशन की तिथि\s*:-"), "प्रकाशन की तिथि :-"),
        (re.compile(r"योग्यता तिथि"), "अर्हता तिथि"),
        (re.compile(r"संशोधन का प्रकार"), "पुनरीक्षण का प्रकार"),
        (re.compile(r"संशोधन का वर्ष"), "पुनरीक्षण का वर्ष"),
        (re.compile(r"संशोधन का विवरण"), "पुनरीक्षण का विवरण"),
        (re.compile(r"सुधार का प्रकार"), "पुनरीक्षण का प्रकार"),
        (re.compile(r"सुधार का वर्ष"), "पुनरीक्षण का वर्ष"),
        (re.compile(r"सुधार का विवरण"), "पुनरीक्षण का विवरण"),
        (re.compile(r"के पूरक-1"), "के अनुपूरक-1"),
        (re.compile(r"अतिरिक्त मतदान केंद्र"), "सहायक मतदान केंद्र"),
        (re.compile(r"\bतीसरा लिंग\b"), "तृतीय लिंग"),
        (re.compile(r"कुल मतदाता\s+प्रारंभिक क्रम संख्या\s+अंतिम क्रम संख्या"), "कुल मतदाता प्रारंभिक क्रम सं. अंतिम क्रम सं."),
        (re.compile(r"प्रारंभिक क्रम संख्या"), "प्रारंभिक क्रम सं."),
        (re.compile(r"अंतिम क्रम संख्या"), "अंतिम क्रम सं."),
        (re.compile(r"\s{2,}"), " "),
    ],
    "en": [
        (re.compile(r"\bDate of publication\s*:-", re.I), "Date of Publication :-"),
        (re.compile(r"\bAge\s+01-01-2027\b", re.I), "Age as on 01-01-2027"),
        (re.compile(r"\bSAS Municipality\b", re.I), "S.A.S. Nagar"),
        (re.compile(r"\bElectoral Registration Officer'?s Signature\b", re.I), "Signature of Electoral Registration Officer"),
        (re.compile(r"\s{2,}"), " "),
    ],
}

EXACT_GLOSSARIES: dict[str, dict[str, str]] = {
    "hi": {
        "ਜਨਰਲ": "सामान्य",
        "ਪੁਰਸ਼": "पुरुष",
        "ਇਸਤਰੀ": "महिला",
        "ਤੀਜਾ ਲਿੰਗ": "तृतीय लिंग",
        "ਜੋੜ": "योग",
        "ਕੁੱਲ ਵੋਟਰ": "कुल मतदाता",
        "ਅਸਲ ਸੂਚੀ": "मूल सूची",
        "ਮੁੱਖ ਸੂਚੀ": "मुख्य सूची",
        "ਮਨਾਣਾ": "मनाना",
        "ਬਲੌਂਗੀ": "बलौंगी",
        "1-ਮਨਾਣਾ": "1-मनाना",
        "1 - ਮਨਾਣਾ": "1 - मनाना",
        "ਵਾਰਡ": "वार्ड",
        "ਤਹਿਸੀਲ": "तहसील",
        "ਜ਼ਿਲ੍ਹਾ": "ज़िला",
        "ਪੁਲਿਸ ਸਟੇਸ਼ਨ": "पुलिस थाना",
        "ਪਿੰਨ ਕੋਡ": "पिन कोड",
        "ਮੁੱਖ ਪਿੰਡ/ ਸ਼ਹਿਰ": "मुख्य गाँव/ शहर",
        "ਫੋਟੋ ਉਪਲਬਧ ਹੈ": "फोटो उपलब्ध है",
        "ਵੋਟਰਾਂ ਦੀ ਸਾਰਣੀ": "मतदाता सारणी",
        "A) ਵੋਟਰਾਂ ਦੀ ਗਿਣਤੀ": "A) मतदाताओं की संख्या",
        "ਵੋਟਰਾਂ ਦੀ ਗਿਣਤੀ": "मतदाताओं की संख्या",
        "ਵੋਟਰ ਸੂਚੀ ਦੀ ਕਿਸਮ": "मतदाता सूची का प्रकार",
        "ਵੋਟਰ ਸੂਚੀ ਦੀ ਪਹਿਚਾਣ :": "मतदाता सूची की पहचान :",
        "ਪੋਲਿੰਗ ਸਟੇਸ਼ਨ ਦਾ ਪਤਾ: :": "मतदान केंद्र का पता :",
        "ਪੋਲਿੰਗ ਸਟੇਸ਼ਨ ਦਾ ਨੰ. ਅਤੇ ਨਾਮ :": "मतदान केंद्र की सं. व नाम :",
        "ਪੋਲਿੰਗ ਸਟੇਸ਼ਨ ਦੀ ਕਿਸਮ (ਪੁਰਸ਼/ਇਸਤਰੀ/ਜਨਰਲ)": "मतदान केंद्र का प्रकार (पुरुष/महिला/सामान्य)",
        "ਇਸ ਭਾਗ ਵਿੱਚ ਸਹਾਇਕ ਪੋਲਿੰਗ ਸਟੇਸ਼ਨ ਦੀ ਗਿਣਤੀ :": "इस भाग में सहायक मतदान केंद्रों की संख्या :",
        "ਭਾਗ ਵਿੱਚ ਸੈਕਸ਼ਨਾਂ ਦੇ ਨੰ. ਅਤੇ ਨਾਮ": "भाग में अनुभागों की सं. व नाम",
        "2. ਭਾਗ ਅਤੇ ਪੋਲਿੰਗ ਏਰੀਏ ਦਾ ਵੇਰਵਾ": "2. भाग एवं मतदान क्षेत्र का विवरण",
        "3. ਪੋਲਿੰਗ ਸਟੇਸ਼ਨ ਦੇ ਵੇਰਵੇ": "3. मतदान केंद्र का विवरण",
        "4. ਵੋਟਰਾਂ ਦੀ ਗਿਣਤੀ": "4. मतदाताओं की संख्या",
        "1. ਸੁਧਾਈ ਦਾ ਵੇਰਵਾ": "1. पुनरीक्षण का विवरण",
        "ਸੁਧਾਈ ਦਾ ਸਾਲ :": "पुनरीक्षण का वर्ष :",
        "ਸੁਧਾਈ ਦੀ ਕਿਸਮ :": "पुनरीक्षण का प्रकार :",
        "ਯੋਗਤਾ ਮਿਤੀ :": "अर्हता तिथि :",
        "ਪ੍ਰਕਾਸ਼ਨਾ ਦੀ ਮਿਤੀ :": "प्रकाशन की तिथि :",
        "ਭਾਗ ਨੰਬਰ : 1": "भाग संख्या : 1",
        "ਵਿਧਾਨ ਸਭਾ ਚੋਣ ਹਲਕੇ ਦਾ ਨੰ., ਨਾਮ : 53-ਐਸ.ਏ.ਐਸ. ਨਗਰ": "विधान सभा निर्वाचन क्षेत्र की सं., नाम : 53-एस.ए.एस. नगर",
        "ਵਿਧਾਨ ਸਭਾ ਚੋਣ ਹਲਕੇ ਦਾ ਨੰਬਰ, ਨਾਮ ਅਤੇ ਰਾਖਵੇਂਕਰਨ ਦੀ ਸਥਿਤੀ : 53 - ਐਸ.ਏ.ਐਸ. ਨਗਰ (ਜਨਰਲ)": "विधान सभा निर्वाचन क्षेत्र की सं., नाम और आरक्षण की स्थिति : 53 - एस.ए.एस. नगर (सामान्य)",
        "ਲੋਕ ਸਭਾ ਚੋਣ ਹਲਕੇ ਦਾ ਨੰ., ਨਾਮ ਅਤੇ ਰਾਖਵੇਂਕਰਨ ਦੀ ਸਥਿਤੀ ਜਿਸ ਵਿੱਚ ਵਿਧਾਨ ਸਭਾ ਚੋਣ ਹਲਕਾ ਸਥਿਤ ਹੈ : 6 - ਅਨੰਦਪੁਰ ਸਾਹਿਬ": "लोक सभा निर्वाचन क्षेत्र की सं., नाम और आरक्षण की स्थिति जिसमें विधान सभा निर्वाचन क्षेत्र स्थित है : 6 - आनंदपुर साहिब",
        "ਵਿਸ਼ੇਸ਼ ਗਹਿਰੀ ਸੁਧਾਈ ਸਾਲ 2026 ਦੇ ਅਨੁਪੂਰਕ-1 ਦੇ ਏਕੀਕਰਨ ਸਮੇਤ ਵਿਸ਼ੇਸ਼ ਸਰਸਰੀ ਸੁਧਾਈ ਸਾਲ 2027 ਦੀ ਖਰੜਾ (ਡਰਾਫ਼ਟ) ਵੋਟਰ ਸੂਚੀ ।": "विशेष गहन पुनरीक्षण वर्ष 2026 के अनुपूरक-1 के एकीकरण सहित विशेष संक्षिप्त पुनरीक्षण वर्ष 2027 की ड्राफ्ट मतदाता सूची।",
        "ਸ਼ੁਰੂ ਦਾ ਲੜੀ ਨੰ": "प्रारंभिक क्रम सं.",
        "ਆਖਰੀ ਲੜੀ ਨੰ.": "अंतिम क्रम सं.",
        "ਚੋਣਕਾਰ ਰਜਿਸਟ੍ਰੇਸ਼ਨ ਅਫ਼ਸਰ ਦੇ ਹਸਤਾਖਰ": "निर्वाचक रजिस्ट्रीकरण अधिकारी के हस्ताक्षर",
        "ਸੈਕਸ਼ਨ ਨੰ. ਅਤੇ ਨਾਮ 1-ਮਨਾਣਾ": "अनुभाग सं. व नाम 1-मनाना",
    },
    "en": {
        "ਵੋਟਰ ਸੂਚੀ 2027 S19 ਪੰਜਾਬ": "Electoral Roll 2027 S19 Punjab",
        "ਜਨਰਲ": "General",
        "ਪੁਰਸ਼": "Male",
        "ਇਸਤਰੀ": "Female",
        "ਤੀਜਾ ਲਿੰਗ": "Third Gender",
        "ਜੋੜ": "Total",
        "ਕੁੱਲ ਵੋਟਰ": "Total Electors",
        "ਅਸਲ ਸੂਚੀ": "Original Roll",
        "ਮੁੱਖ ਸੂਚੀ": "Main Roll",
        "ਮਨਾਣਾ": "Manana",
        "ਬਲੌਂਗੀ": "Balongi",
        "1-ਮਨਾਣਾ": "1-Manana",
        "1 - ਮਨਾਣਾ": "1 - Manana",
        "ਵਾਰਡ": "Ward",
        "ਤਹਿਸੀਲ": "Tehsil",
        "ਜ਼ਿਲ੍ਹਾ": "District",
        "ਪੁਲਿਸ ਸਟੇਸ਼ਨ": "Police Station",
        "ਪਿੰਨ ਕੋਡ": "Pin Code",
        "ਮੁੱਖ ਪਿੰਡ/ ਸ਼ਹਿਰ": "Main Town/ Village",
        "ਸਾਹਿਬਜਾਦਾ ਅਜੀਤ ਸਿੰਘ ਨਗਰ": "Sahibzada Ajit Singh Nagar",
        "ਸਾਹਿਬਜ਼ਾਦਾ ਅਜੀਤ ਸਿੰਘ ਨਗਰ": "Sahibzada Ajit Singh Nagar",
        "ਸਰਕਾਰੀ ਪ੍ਰਾਇਮਰੀ ਸਕੂਲ, ਮਨਾਣਾ": "Government Primary School, Manana",
        "ਫੋਟੋ ਉਪਲਬਧ ਹੈ": "Photo Available",
        "ਵੋਟਰਾਂ ਦੀ ਸਾਰਣੀ": "Table of Electors",
        "A) ਵੋਟਰਾਂ ਦੀ ਗਿਣਤੀ": "A) Number of Electors",
        "ਵੋਟਰਾਂ ਦੀ ਗਿਣਤੀ": "Number of Electors",
        "ਵੋਟਰ ਸੂਚੀ ਦੀ ਕਿਸਮ": "Type of Roll",
        "ਵੋਟਰ ਸੂਚੀ ਦੀ ਪਹਿਚਾਣ :": "Roll Identification :",
        "ਪੋਲਿੰਗ ਸਟੇਸ਼ਨ ਦਾ ਪਤਾ: :": "Address of Polling Station :",
        "ਪੋਲਿੰਗ ਸਟੇਸ਼ਨ ਦਾ ਨੰ. ਅਤੇ ਨਾਮ :": "Polling Station No. and Name :",
        "ਪੋਲਿੰਗ ਸਟੇਸ਼ਨ ਦੀ ਕਿਸਮ (ਪੁਰਸ਼/ਇਸਤਰੀ/ਜਨਰਲ)": "Type of Polling Station (Male/Female/General)",
        "ਇਸ ਭਾਗ ਵਿੱਚ ਸਹਾਇਕ ਪੋਲਿੰਗ ਸਟੇਸ਼ਨ ਦੀ ਗਿਣਤੀ :": "Number of Auxiliary Polling Stations in this Part :",
        "ਭਾਗ ਵਿੱਚ ਸੈਕਸ਼ਨਾਂ ਦੇ ਨੰ. ਅਤੇ ਨਾਮ": "No. and Name of Sections in the Part",
        "2. ਭਾਗ ਅਤੇ ਪੋਲਿੰਗ ਏਰੀਏ ਦਾ ਵੇਰਵਾ": "2. Details of Part and Polling Area",
        "3. ਪੋਲਿੰਗ ਸਟੇਸ਼ਨ ਦੇ ਵੇਰਵੇ": "3. Polling Station Details",
        "4. ਵੋਟਰਾਂ ਦੀ ਗਿਣਤੀ": "4. Number of Electors",
        "1. ਸੁਧਾਈ ਦਾ ਵੇਰਵਾ": "1. Details of Revision",
        "ਸੁਧਾਈ ਦਾ ਸਾਲ :": "Year of Revision :",
        "ਸੁਧਾਈ ਦੀ ਕਿਸਮ :": "Type of Revision :",
        "ਵਿਸ਼ੇਸ਼ ਸਰਸਰੀ ਸੁਧਾਈ 2027": "Special Summary Revision 2027",
        "ਯੋਗਤਾ ਮਿਤੀ :": "Qualifying Date :",
        "ਪ੍ਰਕਾਸ਼ਨਾ ਦੀ ਮਿਤੀ :": "Date of Publication :",
        "ਪ੍ਰਕਾਸ਼ਨਾ ਦੀ ਮਿਤੀ :- 12-11-2026": "Date of Publication :- 12-11-2026",
        "ਉਮਰ 01-01-2027": "Age as on 01-01-2027",
        "ਭਾਗ ਨੰਬਰ : 1": "Part No. : 1",
        "ਵਿਧਾਨ ਸਭਾ ਚੋਣ ਹਲਕੇ ਦਾ ਨੰ., ਨਾਮ : 53-ਐਸ.ਏ.ਐਸ. ਨਗਰ": "Assembly Constituency No., Name : 53-S.A.S. Nagar",
        "ਵਿਧਾਨ ਸਭਾ ਚੋਣ ਹਲਕੇ ਦਾ ਨੰਬਰ, ਨਾਮ ਅਤੇ ਰਾਖਵੇਂਕਰਨ ਦੀ ਸਥਿਤੀ : 53 - ਐਸ.ਏ.ਐਸ. ਨਗਰ (ਜਨਰਲ)": "Assembly Constituency No., Name and Reservation Status : 53 - S.A.S. Nagar (General)",
        "ਲੋਕ ਸਭਾ ਚੋਣ ਹਲਕੇ ਦਾ ਨੰ., ਨਾਮ ਅਤੇ ਰਾਖਵੇਂਕਰਨ ਦੀ ਸਥਿਤੀ ਜਿਸ ਵਿੱਚ ਵਿਧਾਨ ਸਭਾ ਚੋਣ ਹਲਕਾ ਸਥਿਤ ਹੈ : 6 - ਅਨੰਦਪੁਰ ਸਾਹਿਬ": "Parliamentary Constituency No., Name and Reservation Status in which Assembly Constituency is located : 6 - Anandpur Sahib",
        "ਵਿਸ਼ੇਸ਼ ਗਹਿਰੀ ਸੁਧਾਈ ਸਾਲ 2026 ਦੇ ਅਨੁਪੂਰਕ-1 ਦੇ ਏਕੀਕਰਨ ਸਮੇਤ ਵਿਸ਼ੇਸ਼ ਸਰਸਰੀ ਸੁਧਾਈ ਸਾਲ 2027 ਦੀ ਖਰੜਾ (ਡਰਾਫ਼ਟ) ਵੋਟਰ ਸੂਚੀ ।": "Draft Electoral Roll of Special Summary Revision 2027 including integration of Supplement-1 of Special Intensive Revision 2026.",
        "ਸ਼ੁਰੂ ਦਾ ਲੜੀ ਨੰ": "Starting Serial No.",
        "ਆਖਰੀ ਲੜੀ ਨੰ.": "Ending Serial No.",
        "ਚੋਣਕਾਰ ਰਜਿਸਟ੍ਰੇਸ਼ਨ ਅਫ਼ਸਰ ਦੇ ਹਸਤਾਖਰ": "Signature of Electoral Registration Officer",
        "ਸੈਕਸ਼ਨ ਨੰ. ਅਤੇ ਨਾਮ 1-ਮਨਾਣਾ": "Section No. and Name 1-Manana",
    },
}


def has_gurmukhi(text: str) -> bool:
    return bool(GURMUKHI_RE.search(text))


def normalize_gurmukhi(text: str) -> str:
    """Collapse duplicate Gurmukhi combining marks produced by some PDF generators."""
    text = DUP_GURMUKHI_MARKS_RE.sub(r"\1", text)
    return re.sub(r"\s+", " ", text).strip()


def normalize_devanagari(text: str) -> str:
    return DUP_DEVANAGARI_MARKS_RE.sub(r"\1", text)


def transliterate_gurmukhi_to_devanagari(text: str) -> str:
    """Phonetically convert a Gurmukhi proper name into Devanagari."""
    s = normalize_gurmukhi(text).translate(GURMUKHI_DIGITS)
    tokens = re.split(r"(\s+)", s)
    out_tokens: list[str] = []

    for tok in tokens:
        if not tok or tok.isspace():
            out_tokens.append(tok)
            continue
        if tok == "ਸਿੰਘ":
            out_tokens.append("सिंह")
            continue

        res: list[str] = []
        i = 0
        n = len(tok)
        while i < n:
            ch = tok[i]
            if ch == "ੲ" and i + 1 < n and tok[i + 1] in ("ਿ", "ੀ", "ੇ"):
                res.append({"ਿ": "इ", "ੀ": "ई", "ੇ": "ए"}[tok[i + 1]])
                i += 2
                continue
            if ch == "ੳ" and i + 1 < n and tok[i + 1] in ("ੁ", "ੂ", "ੋ"):
                res.append({"ੁ": "उ", "ੂ": "ऊ", "ੋ": "ओ"}[tok[i + 1]])
                i += 2
                continue
            if ch == "ਅ" and i + 1 < n and tok[i + 1] in ("ਾ", "ੈ", "ੌ"):
                res.append({"ਾ": "आ", "ੈ": "ऐ", "ੌ": "औ"}[tok[i + 1]])
                i += 2
                continue
            if ch == "\u0A71":
                if i + 1 < n:
                    nxt = (
                        tok[i + 1 : i + 3]
                        if (i + 2 < n and tok[i + 2] == "\u0A3C")
                        else tok[i + 1]
                    )
                    c_dev = CONSONANTS.get(nxt)
                    if c_dev:
                        res.append(UNASPIRATED_PAIR.get(c_dev, c_dev) + "्")
                i += 1
                continue
            if i + 1 < n and tok[i + 1] == "\u0A3C" and tok[i : i + 2] in CONSONANTS:
                res.append(CONSONANTS[tok[i : i + 2]])
                i += 2
                continue
            if ch in CONSONANTS:
                res.append(CONSONANTS[ch])
            elif ch in INDEP_VOWELS:
                res.append(INDEP_VOWELS[ch])
            elif ch in MATRAS:
                res.append(MATRAS[ch])
            elif ch == "ੳ":
                res.append("ओ")
            elif ch == "ੲ":
                res.append("इ")
            elif ch == "।":
                res.append("।")
            elif ch == "\u0A3C":
                res.append("\u093C")
            else:
                res.append(ch)
            i += 1

        word = "".join(res)
        word = re.sub(r"सिंघ\b", "सिंह", word)
        out_tokens.append(normalize_devanagari(word))

    return "".join(out_tokens)


def transliterate_gurmukhi_to_english(text: str) -> str:
    """Phonetically Romanize a Gurmukhi proper name into standard Indian English."""
    s = normalize_gurmukhi(text).translate(GURMUKHI_DIGITS)
    tokens = re.split(r"(\s+)", s)
    out_tokens: list[str] = []

    for tok in tokens:
        if not tok or tok.isspace():
            out_tokens.append(tok)
            continue
        if tok == "ਸਿੰਘ":
            out_tokens.append("Singh")
            continue
        if tok in ("ਕੌਰ", "ਕੋਰ"):
            out_tokens.append("Kaur")
            continue
        if tok in ("ਮੁਹੰਮਦ", "ਮੋਹੱਮਦ"):
            out_tokens.append("Mohammad")
            continue
        if not has_gurmukhi(tok):
            out_tokens.append(tok)
            continue

        units: list[tuple[str, str]] = []
        i, n = 0, len(tok)
        while i < n:
            ch = tok[i]
            if ch == "ੲ" and i + 1 < n and tok[i + 1] in ("ਿ", "ੀ", "ੇ"):
                units.append(("V", {"ਿ": "i", "ੀ": "ee", "ੇ": "e"}[tok[i + 1]]))
                i += 2
                continue
            if ch == "ੳ" and i + 1 < n and tok[i + 1] in ("ੁ", "ੂ", "ੋ"):
                units.append(("V", {"ੁ": "u", "ੂ": "oo", "ੋ": "o"}[tok[i + 1]]))
                i += 2
                continue
            if ch == "ਅ" and i + 1 < n and tok[i + 1] in ("ਾ", "ੈ", "ੌ"):
                units.append(("V", {"ਾ": "a", "ੈ": "ai", "ੌ": "au"}[tok[i + 1]]))
                i += 2
                continue
            if ch == "\u0A71":
                units.append(("ADDAK", ""))
                i += 1
                continue
            if i + 1 < n and tok[i + 1] == "\u0A3C" and tok[i : i + 2] in EN_CONSONANTS:
                units.append(("C", tok[i : i + 2]))
                i += 2
                continue
            if ch in EN_CONSONANTS:
                units.append(("C", ch))
            elif ch in EN_INDEP_VOWELS:
                units.append(("V", EN_INDEP_VOWELS[ch]))
            elif ch in EN_MATRAS:
                is_end = i == n - 1
                val = "i" if (ch == "ੀ" and is_end) else ("u" if (ch == "ੂ" and is_end) else EN_MATRAS[ch])
                units.append(("M", val))
            elif ch == "੍":
                units.append(("HAL", ""))
            elif ch in ("ੰ", "ਂ", "ਁ"):
                units.append(("NAS", ""))
            else:
                units.append(("O", ch))
            i += 1

        res: list[str] = []
        u_len = len(units)
        for idx, (kind, val) in enumerate(units):
            if kind == "ADDAK":
                if idx + 1 < u_len and units[idx + 1][0] == "C":
                    res.append(EN_CONSONANTS[units[idx + 1][1]][0])
            elif kind == "C":
                res.append(EN_CONSONANTS[val])
                nxt = units[idx + 1][0] if idx + 1 < u_len else None
                nxt2 = units[idx + 2][0] if idx + 2 < u_len else None
                if nxt in ("M", "HAL", "V", "O", None):
                    pass
                elif nxt in ("NAS", "ADDAK"):
                    res.append("a")
                elif nxt == "C":
                    # Suppress inherent schwa before a conjunct cluster (e.g. ਹਰਪ੍ਰੀਤ -> Harpreet).
                    if nxt2 == "HAL":
                        pass
                    else:
                        has_prev_short_v = idx > 0 and (
                            units[idx - 1][0] in ("V", "M")
                            or (units[idx - 1][0] == "C" and res[-2].endswith("a"))
                        )
                        nxt_has_v = nxt2 in ("M", "V", "NAS")
                        if idx == 0 or not has_prev_short_v or not nxt_has_v:
                            if (
                                idx >= 2
                                and units[idx - 2] == ("M", "i")
                                and units[idx - 1][0] == "NAS"
                                and val == "ਦ"
                                and idx + 1 == u_len - 1
                                and units[idx + 1] == ("C", "ਰ")
                            ):
                                res.append("e")
                            else:
                                res.append("a")
            elif kind == "NAS":
                nxt_c = units[idx + 1][1] if (idx + 1 < u_len and units[idx + 1][0] == "C") else ""
                res.append("m" if nxt_c in ("ਪ", "ਫ", "ਬ", "ਭ", "ਮ") else "n")
            else:
                res.append(val)

        word = "".join(res)
        if word and word[0].isalpha():
            word = word[0].upper() + word[1:]
        out_tokens.append(word)

    return "".join(out_tokens)


def transliterate_name(text: str, target_lang: str) -> str:
    if target_lang == "hi":
        return transliterate_gurmukhi_to_devanagari(text)
    return transliterate_gurmukhi_to_english(text)


class PunjabiPDFTranslator:
    """Hybrid translator combining structured rules, transliteration, and NLLB-200."""

    def __init__(self, model_id: str = "facebook/nllb-200-distilled-600M", batch_size: int = 32):
        self.model_id = model_id
        self.batch_size = batch_size
        self._tokenizer = None
        self._model = None
        self._device = "cpu"
        self.cache: dict[str, dict[str, str]] = {"hi": {}, "en": {}}

    def _load_model(self) -> None:
        if self._model is not None:
            return
        t0 = time.time()
        print(f"Loading translation model: {self.model_id} ...")
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_id, src_lang="pan_Guru")
        self._model = AutoModelForSeq2SeqLM.from_pretrained(self.model_id)
        if torch.backends.mps.is_available():
            self._device = "mps"
        elif torch.cuda.is_available():
            self._device = "cuda"
        else:
            self._device = "cpu"
        self._model = self._model.to(self._device)
        self._model.eval()
        print(f"Model ready on {self._device} in {time.time() - t0:.1f}s")

    @staticmethod
    def _postprocess(text: str, target_lang: str) -> str:
        out = text.strip()
        if target_lang == "hi":
            out = normalize_devanagari(out)
        for pat, rep in POST_REPLACEMENTS.get(target_lang, []):
            out = pat.sub(rep, out)
        return out.strip()

    def try_rule_translate(self, norm_pa: str, target_lang: str) -> str | None:
        """Translate deterministic structured strings without hitting the neural model."""
        glossary = EXACT_GLOSSARIES[target_lang]
        cfg = LANG_CONFIG[target_lang]

        if norm_pa in glossary:
            return glossary[norm_pa]

        if norm_pa.startswith(":"):
            rest = norm_pa[1:].strip()
            if not rest:
                return ":"
            if rest in glossary:
                return f": {glossary[rest]}"
            return None

        for pat, prefix_map in VOTER_NAME_PREFIXES:
            m = pat.match(norm_pa)
            if m:
                val = m.group(1).strip()
                return f"{prefix_map[target_lang]}{transliterate_name(val, target_lang)}".rstrip()

        m_age = AGE_GENDER_RE.match(norm_pa)
        if m_age:
            age = m_age.group(1).translate(GURMUKHI_DIGITS)
            g_pa = m_age.group(2).strip()
            g_tgt = GENDER_MAP[target_lang].get(g_pa)
            if g_tgt:
                return cfg["age_fmt"].format(age=age, gender=g_tgt)

        m_hno = HOUSE_NO_RE.match(norm_pa)
        if m_hno:
            val = m_hno.group(1).strip().translate(GURMUKHI_DIGITS)
            if not has_gurmukhi(val):
                return f"{cfg['house_prefix']}{val}".rstrip()
            return f"{cfg['house_prefix']}{transliterate_name(val, target_lang)}"

        m_ft = PAGE_FOOTER_RE.match(norm_pa)
        if m_ft:
            tot = m_ft.group(1).translate(GURMUKHI_DIGITS)
            cur = m_ft.group(2).translate(GURMUKHI_DIGITS)
            return cfg["footer_fmt"].format(tot=tot, cur=cur)

        return None

    def translate_many(self, texts: list[str], target_lang: str) -> dict[str, str]:
        """Translate unique normalized Punjabi strings into target_lang ('hi' or 'en')."""
        lang_cache = self.cache.setdefault(target_lang, {})
        nllb_code = LANG_CONFIG[target_lang]["nllb_code"]
        results: dict[str, str] = {}
        to_model: list[str] = []

        for raw in texts:
            pa = normalize_gurmukhi(raw)
            if not pa:
                results[pa] = ""
                continue
            if pa in lang_cache:
                results[pa] = lang_cache[pa]
                continue
            ruled = self.try_rule_translate(pa, target_lang)
            if ruled is not None:
                results[pa] = ruled
                lang_cache[pa] = ruled
            elif pa not in to_model:
                to_model.append(pa)

        if to_model:
            self._load_model()
            assert self._tokenizer is not None and self._model is not None
            bos_id = self._tokenizer.convert_tokens_to_ids(nllb_code)
            for start in range(0, len(to_model), self.batch_size):
                batch = to_model[start : start + self.batch_size]
                stripped = [b[1:].strip() if b.startswith(":") else b for b in batch]
                inputs = self._tokenizer(
                    stripped, return_tensors="pt", padding=True, truncation=True, max_length=256
                ).to(self._device)
                with torch.no_grad():
                    out_ids = self._model.generate(
                        **inputs,
                        forced_bos_token_id=bos_id,
                        max_new_tokens=200,
                        num_beams=4,
                    )
                preds = self._tokenizer.batch_decode(out_ids, skip_special_tokens=True)
                for src, pred in zip(batch, preds):
                    tgt = self._postprocess(pred, target_lang)
                    if src.startswith(":"):
                        tgt = f": {tgt}"
                    results[src] = tgt
                    lang_cache[src] = tgt

        return results


def get_page_lines(page: pymupdf.Page) -> tuple[list[tuple[float, float, float]], list[tuple[float, float, float]]]:
    """Return horizontal (x0, x1, y) and vertical (y0, y1, x) drawing segments."""
    h_lines: list[tuple[float, float, float]] = []
    v_lines: list[tuple[float, float, float]] = []
    for dr in page.get_drawings():
        for it in dr["items"]:
            kind = it[0]
            if kind == "l":
                p1, p2 = it[1], it[2]
                if abs(p1.y - p2.y) < 1.5 and abs(p1.x - p2.x) > 8:
                    h_lines.append((min(p1.x, p2.x), max(p1.x, p2.x), (p1.y + p2.y) / 2))
                elif abs(p1.x - p2.x) < 1.5 and abs(p1.y - p2.y) > 8:
                    v_lines.append((min(p1.y, p2.y), max(p1.y, p2.y), (p1.x + p2.x) / 2))
            elif kind == "re":
                r = it[1]
                if r.width > 8 and r.height > 8:
                    h_lines.append((r.x0, r.x1, r.y0))
                    h_lines.append((r.x0, r.x1, r.y1))
                    v_lines.append((r.y0, r.y1, r.x0))
                    v_lines.append((r.y0, r.y1, r.x1))
    return h_lines, v_lines


def has_h_sep(h_lines: list[tuple[float, float, float]], x0: float, x1: float, y_top: float, y_bot: float) -> bool:
    for lx0, lx1, ly in h_lines:
        if y_top <= ly <= y_bot and min(x1, lx1) - max(x0, lx0) > 5:
            return True
    return False


def has_v_sep(v_lines: list[tuple[float, float, float]], y0: float, y1: float, x_left: float, x_right: float) -> bool:
    for ly0, ly1, lx in v_lines:
        if x_left <= lx <= x_right and min(y1, ly1) - max(y0, ly0) > 4:
            return True
    return False


def extract_segments(page: pymupdf.Page, v_lines: list[tuple[float, float, float]]) -> tuple[list[dict[str, Any]], list[pymupdf.Rect]]:
    """Extract horizontally merged line segments (both Gurmukhi and non-Gurmukhi)."""
    raw_lines: list[dict[str, Any]] = []
    for b in page.get_text("dict")["blocks"]:
        if b["type"] != 0:
            continue
        for l in b["lines"]:
            spans = sorted(l["spans"], key=lambda s: s["bbox"][0])
            if not spans:
                continue
            cur = [spans[0]]
            groups: list[list[dict[str, Any]]] = []
            for s in spans[1:]:
                gap = s["bbox"][0] - cur[-1]["bbox"][2]
                if gap <= 14.0 and abs(s["bbox"][1] - cur[-1]["bbox"][1]) <= 4.0 and not has_v_sep(
                    v_lines, s["bbox"][1], s["bbox"][3], cur[-1]["bbox"][2], s["bbox"][0]
                ):
                    cur.append(s)
                else:
                    groups.append(cur)
                    cur = [s]
            groups.append(cur)
            for grp in groups:
                txt = "".join(s["text"] for s in grp)
                if not txt.strip():
                    continue
                raw_lines.append({
                    "x0": min(s["bbox"][0] for s in grp),
                    "y0": min(s["bbox"][1] for s in grp),
                    "x1": max(s["bbox"][2] for s in grp),
                    "y1": max(s["bbox"][3] for s in grp),
                    "size": max(s["size"] for s in grp),
                    "bold": any("Bold" in s["font"] for s in grp),
                    "color": grp[0]["color"],
                    "text": txt,
                    "rects": [pymupdf.Rect(s["bbox"]) for s in grp],
                })

    raw_lines.sort(key=lambda d: (round(d["y0"], 1), round(d["x0"], 1)))

    merged_same_y: list[dict[str, Any]] = []
    for seg in raw_lines:
        if (
            merged_same_y
            and abs(seg["y0"] - merged_same_y[-1]["y0"]) <= 2.5
            and 0 <= seg["x0"] - merged_same_y[-1]["x1"] <= 10.0
            and abs(seg["size"] - merged_same_y[-1]["size"]) <= 1.0
            and not has_v_sep(
                v_lines,
                min(seg["y0"], merged_same_y[-1]["y0"]),
                max(seg["y1"], merged_same_y[-1]["y1"]),
                merged_same_y[-1]["x1"],
                seg["x0"],
            )
        ):
            prev = merged_same_y[-1]
            prev["text"] = prev["text"].rstrip() + " " + seg["text"].lstrip()
            prev["x1"] = max(prev["x1"], seg["x1"])
            prev["y0"] = min(prev["y0"], seg["y0"])
            prev["y1"] = max(prev["y1"], seg["y1"])
            prev["bold"] = prev["bold"] or seg["bold"]
            prev["rects"].extend(seg["rects"])
        else:
            merged_same_y.append(seg)

    gurmukhi_segs = [s for s in merged_same_y if has_gurmukhi(s["text"])]
    other_rects = [
        pymupdf.Rect(s["x0"], s["y0"], s["x1"], s["y1"])
        for s in merged_same_y
        if not has_gurmukhi(s["text"])
    ]
    return gurmukhi_segs, other_rects


def group_paragraphs(
    segs: list[dict[str, Any]],
    h_lines: list[tuple[float, float, float]],
) -> list[dict[str, Any]]:
    """Group multi-line centered headings/paragraphs and wrapped fields into single blocks."""
    used = [False] * len(segs)
    groups: list[dict[str, Any]] = []

    for i, first in enumerate(segs):
        if used[i]:
            continue
        used[i] = True
        items = [first]

        while True:
            last = items[-1]
            last_cx = (last["x0"] + last["x1"]) / 2
            merged_any = False

            for j in range(i + 1, len(segs)):
                if used[j]:
                    continue
                cand = segs[j]
                dy = cand["y0"] - last["y1"]
                if dy < -1.0 or dy > max(last["size"], cand["size"]) * 1.65:
                    continue
                if abs(last["size"] - cand["size"]) > 1.0 or last["bold"] != cand["bold"]:
                    continue
                if min(last["x1"], cand["x1"]) - max(last["x0"], cand["x0"]) <= 0:
                    continue
                x_union0 = min(last["x0"], cand["x0"])
                x_union1 = max(last["x1"], cand["x1"])
                if has_h_sep(h_lines, x_union0, x_union1, last["y1"] - 1.0, cand["y0"] + 1.0):
                    continue

                cand_cx = (cand["x0"] + cand["x1"]) / 2
                is_centered_wrap = (
                    abs(last_cx - cand_cx) <= 15.0
                    and abs(last["x0"] - cand["x0"]) > 1.5
                    and not (":" in last["text"] and ":" in cand["text"])
                )
                first_txt = items[0]["text"].strip()
                is_voter_cont = (
                    any(first_txt.startswith(p) for p in ("ਨਾਮ", "ਪਿਤਾ", "ਪਤੀ", "ਮਾਤਾ", "ਹੋਰ"))
                    and (":" not in cand["text"])
                    and abs(cand["x0"] - items[0]["x0"]) <= 15.0
                )
                if is_centered_wrap or is_voter_cont:
                    used[j] = True
                    items.append(cand)
                    merged_any = True
                    break

            if not merged_any:
                break

        text = " ".join(x["text"].strip() for x in items)
        x0 = min(x["x0"] for x in items)
        y0 = min(x["y0"] for x in items)
        x1 = max(x["x1"] for x in items)
        y1 = max(x["y1"] for x in items)
        rects = [r for x in items for r in x["rects"]]

        align = "left"
        if len(items) > 1 and abs(items[0]["x0"] - items[1]["x0"]) > 2.5 and abs(
            (items[0]["x0"] + items[0]["x1"]) / 2 - (items[1]["x0"] + items[1]["x1"]) / 2
        ) <= 12.0:
            align = "center"
        elif items[0]["size"] >= 13.0 and abs((x0 + x1) / 2 - 297.5) <= 20.0:
            align = "center"

        groups.append({
            "x0": x0,
            "y0": y0,
            "x1": x1,
            "y1": y1,
            "size": max(x["size"] for x in items),
            "bold": items[0]["bold"],
            "color": items[0]["color"],
            "text": text,
            "rects": rects,
            "multiline": len(items) > 1,
            "align": align,
        })

    return groups


def compute_insert_rect(
    grp: dict[str, Any],
    all_boxes: list[pymupdf.Rect],
    v_lines: list[tuple[float, float, float]],
    h_lines: list[tuple[float, float, float]],
    page_rect: pymupdf.Rect,
) -> tuple[pymupdf.Rect, str]:
    """Compute a safe bounding box that avoids overlapping neighbors or borders."""
    x0, y0, x1, y1 = grp["x0"], grp["y0"], grp["x1"], grp["y1"]
    orig_rect = pymupdf.Rect(x0, y0, x1, y1)

    left_bound = 8.0
    right_bound = page_rect.width - 8.0
    left_is_border = False
    right_is_border = False
    for ly0, ly1, lx in v_lines:
        if min(y1, ly1) - max(y0, ly0) > 2.0:
            if lx <= x0 + 1.0 and lx + 2.0 > left_bound:
                left_bound = lx + 2.0
                left_is_border = True
            if lx >= x1 - 1.0 and lx - 2.0 < right_bound:
                right_bound = lx - 2.0
                right_is_border = True

    for ob in all_boxes:
        if abs(ob.x0 - x0) < 0.5 and abs(ob.y0 - y0) < 0.5 and abs(ob.x1 - x1) < 0.5:
            continue
        if min(y1, ob.y1) - max(y0, ob.y0) > 1.0:
            if ob.x1 <= x0 + 1.0 and ob.x1 + 3.0 > left_bound:
                left_bound = ob.x1 + 3.0
                left_is_border = False
            if ob.x0 >= x1 - 1.0 and ob.x0 - 3.0 < right_bound:
                right_bound = ob.x0 - 3.0
                right_is_border = False

    top_bound = max(0.0, y0 - 2.0)
    bot_bound = min(page_rect.height, y1 + 4.0)
    for lx0, lx1, ly in h_lines:
        if min(x1, lx1) - max(x0, lx0) > 4.0:
            if ly <= y0 + 0.5:
                top_bound = max(top_bound, ly + 0.5)
            if ly >= y1 - 0.5:
                bot_bound = min(bot_bound, ly - 0.5)

    align = grp["align"]
    if align == "left":
        if x1 > page_rect.width - 35.0 and x0 > page_rect.width * 0.7:
            align = "right"
            new_x0 = max(left_bound, x0 - 60.0)
            new_x1 = min(right_bound, x1 + 2.0)
        else:
            left_space = x0 - left_bound
            right_space = right_bound - x1
            if (
                left_is_border
                and right_is_border
                and left_space > 12.0
                and right_space > 12.0
                and abs(left_space - right_space) < 18.0
            ):
                align = "center"
                half_w = min(left_space, right_space) + (x1 - x0) / 2
                cx = (x0 + x1) / 2
                new_x0 = max(left_bound, cx - half_w)
                new_x1 = min(right_bound, cx + half_w)
            else:
                new_x0 = x0
                new_x1 = max(x1, right_bound)
    elif align == "center":
        cx = (x0 + x1) / 2
        half_w = min(cx - left_bound, right_bound - cx)
        new_x0 = cx - half_w
        new_x1 = cx + half_w
    else:
        new_x0, new_x1 = left_bound, right_bound

    if new_x1 <= new_x0 + 4.0:
        new_x0, new_x1 = orig_rect.x0, orig_rect.x1
    if bot_bound <= top_bound + 4.0:
        top_bound, bot_bound = y0 - 1.0, y1 + 3.0

    return pymupdf.Rect(new_x0, top_bound, new_x1, bot_bound), align


def build_font_css(target_lang: str) -> tuple[str, pymupdf.Archive | None]:
    """Select an appropriate sans-serif font for Hindi or English."""
    if target_lang == "hi":
        kohinoor = Path("/System/Library/Fonts/Kohinoor.ttc")
        if kohinoor.exists():
            archive = pymupdf.Archive(str(kohinoor.parent))
            css = """
            @font-face { font-family: "DocFont"; src: url("Kohinoor.ttc"); }
            * { font-family: "DocFont", sans-serif; margin: 0; padding: 0; }
            """
            return css, archive
    return "* { font-family: sans-serif; margin: 0; padding: 0; }", None


def render_translated_pdf(
    input_path: Path,
    output_path: Path,
    page_data: list[dict[str, Any]],
    translations: dict[str, str],
    target_lang: str,
) -> None:
    """Apply redactions and insert translated text into a fresh copy of the PDF."""
    doc = pymupdf.open(str(input_path))
    css, archive = build_font_css(target_lang)

    for item in page_data:
        page = doc[item["pno"]]
        groups = item["groups"]
        if not groups:
            continue

        for g in groups:
            for r in g["rects"]:
                page.add_redact_annot(r, fill=False)
        page.apply_redactions(
            images=pymupdf.PDF_REDACT_IMAGE_NONE,
            graphics=pymupdf.PDF_REDACT_LINE_ART_NONE,
        )

        for g in groups:
            norm = normalize_gurmukhi(g["text"])
            tgt_text = translations.get(norm, norm)
            if not tgt_text:
                continue

            ins_rect, align = compute_insert_rect(
                g, item["all_boxes"], item["v_lines"], item["h_lines"], page.rect
            )

            color_hex = f"#{g['color']:06x}"
            font_size = round(g["size"] * 0.92, 2) if g["size"] <= 9.0 else round(g["size"], 2)
            weight = "bold" if g["bold"] else "normal"
            wrap_rule = "white-space: normal;" if g["multiline"] else "white-space: nowrap;"
            safe_txt = html.escape(tgt_text)
            snippet = (
                f'<div style="font-size:{font_size}pt; font-weight:{weight}; '
                f'color:{color_hex}; text-align:{align}; line-height:1.18; {wrap_rule}">'
                f"{safe_txt}</div>"
            )
            page.insert_htmlbox(ins_rect, snippet, css=css, archive=archive)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(output_path), garbage=4, deflate=True)
    doc.close()


def _load_cache(translator: PunjabiPDFTranslator, cache_path: Path | None) -> None:
    if cache_path and cache_path.exists():
        loaded = json.loads(cache_path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict) and ("hi" in loaded or "en" in loaded):
            for k in ("hi", "en"):
                if isinstance(loaded.get(k), dict):
                    translator.cache[k] = loaded[k]


def _save_cache(translator: PunjabiPDFTranslator, cache_path: Path | None) -> None:
    if cache_path:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(
            json.dumps(translator.cache, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )


def _resolve_output_file(
    input_path: Path,
    lang: str,
    num_langs: int,
    output_path: Path | None,
    lang_output_dirs: dict[str, Path] | None = None,
    rel_parent: Path | None = None,
) -> Path:
    suffix = LANG_CONFIG[lang]["suffix"]
    if lang_output_dirs and lang in lang_output_dirs:
        sub_dir = lang_output_dirs[lang] / (rel_parent or Path())
        return sub_dir / f"{input_path.stem}_{suffix}.pdf"
    if output_path and num_langs == 1:
        return output_path
    if output_path:
        return output_path.with_name(f"{output_path.stem}_{suffix}{output_path.suffix or '.pdf'}")
    return input_path.with_name(f"{input_path.stem}_{suffix}.pdf")


def translate_pdf(
    input_path: Path,
    langs: list[str],
    output_path: Path | None = None,
    model_id: str = "facebook/nllb-200-distilled-600M",
    batch_size: int = 32,
    cache_path: Path | None = None,
    translator: PunjabiPDFTranslator | None = None,
    lang_output_dirs: dict[str, Path] | None = None,
    rel_parent: Path | None = None,
    force: bool = True,
) -> list[Path]:
    t_start = time.time()
    own_translator = translator is None
    if translator is None:
        translator = PunjabiPDFTranslator(model_id=model_id, batch_size=batch_size)
        _load_cache(translator, cache_path)

    target_files = {
        lang: _resolve_output_file(
            input_path, lang, len(langs), output_path, lang_output_dirs, rel_parent
        )
        for lang in langs
    }
    pending_langs = [
        lang
        for lang in langs
        if force or not (target_files[lang].exists() and target_files[lang].stat().st_size > 0)
    ]
    if not pending_langs:
        print(f"Skipping {input_path.name} (all requested outputs already exist).")
        return [target_files[lang] for lang in langs]

    doc = pymupdf.open(str(input_path))
    page_data: list[dict[str, Any]] = []
    unique_texts: list[str] = []
    seen: set[str] = set()

    print(f"Scanning {len(doc)} pages in {input_path.name} ...")
    for pno, page in enumerate(doc):
        h_lines, v_lines = get_page_lines(page)
        g_segs, other_rects = extract_segments(page, v_lines)
        groups = group_paragraphs(g_segs, h_lines)
        all_boxes = other_rects + [pymupdf.Rect(g["x0"], g["y0"], g["x1"], g["y1"]) for g in groups]

        for g in groups:
            norm = normalize_gurmukhi(g["text"])
            if norm and norm not in seen:
                seen.add(norm)
                unique_texts.append(norm)

        page_data.append({
            "pno": pno,
            "groups": groups,
            "all_boxes": all_boxes,
            "h_lines": h_lines,
            "v_lines": v_lines,
        })
    doc.close()

    print(f"Found {len(unique_texts)} unique Punjabi text units across {len(page_data)} pages.")

    outputs: list[Path] = []
    for lang in pending_langs:
        suffix = LANG_CONFIG[lang]["suffix"]
        out_file = target_files[lang]
        print(f"Translating into {suffix} ...")
        translations = translator.translate_many(unique_texts, lang)
        render_translated_pdf(input_path, out_file, page_data, translations, lang)
        outputs.append(out_file)
        print(f"Saved {suffix} PDF -> {out_file}")

    if own_translator:
        _save_cache(translator, cache_path)

    print(f"Done in {time.time() - t_start:.1f}s")
    return outputs


def translate_folder(
    input_dir: Path,
    langs: list[str],
    hindi_dir: Path,
    english_dir: Path,
    model_id: str,
    batch_size: int,
    cache_path: Path | None,
    force: bool = False,
) -> dict[str, int]:
    """Batch-translate all PDFs in input_dir, saving Hindi and English outputs into separate folders."""
    t_start = time.time()
    pdf_files = sorted(input_dir.rglob("*.pdf"))
    if not pdf_files:
        print(f"No PDF files found in {input_dir}")
        return {"total": 0, "processed": 0, "failed": 0}

    lang_output_dirs = {"hi": hindi_dir, "en": english_dir}
    for lang in langs:
        lang_output_dirs[lang].mkdir(parents=True, exist_ok=True)

    translator = PunjabiPDFTranslator(model_id=model_id, batch_size=batch_size)
    _load_cache(translator, cache_path)

    print(f"Found {len(pdf_files)} PDFs in {input_dir}")
    if "hi" in langs:
        print(f"Hindi output folder:   {hindi_dir}")
    if "en" in langs:
        print(f"English output folder: {english_dir}")

    processed = 0
    failed = 0
    for idx, pdf_path in enumerate(pdf_files, start=1):
        rel_parent = pdf_path.parent.relative_to(input_dir)
        print(f"\n[{idx}/{len(pdf_files)}] Processing {pdf_path.name}")
        try:
            translate_pdf(
                input_path=pdf_path,
                langs=langs,
                model_id=model_id,
                batch_size=batch_size,
                translator=translator,
                lang_output_dirs=lang_output_dirs,
                rel_parent=rel_parent,
                force=force,
            )
            processed += 1
            if idx % 5 == 0 or idx == len(pdf_files):
                _save_cache(translator, cache_path)
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"Failed on {pdf_path.name}: {exc}")

    _save_cache(translator, cache_path)
    print(
        f"\nBatch complete in {time.time() - t_start:.1f}s "
        f"(total={len(pdf_files)}, processed={processed}, failed={failed})"
    )
    return {"total": len(pdf_files), "processed": processed, "failed": failed}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Translate a Punjabi PDF (or folder of PDFs) into Hindi and/or English while preserving layout."
    )
    parser.add_argument(
        "input_path",
        nargs="?",
        default="/Users/tusharrohilla/Desktop/translator/Voter List 53-SAS Nagar (Total)",
        help="Path to an input Punjabi PDF or a folder containing PDFs",
    )
    parser.add_argument(
        "--lang",
        choices=("hi", "en", "both"),
        default="both",
        help="Target language(s): hi, en, or both (default: both)",
    )
    parser.add_argument(
        "-o",
        "--output",
        help="Output PDF path (single-file mode) or base output directory (folder mode)",
    )
    parser.add_argument(
        "--hindi-dir",
        help="Destination folder for Hindi PDFs in folder mode (default: ./translated_hindi)",
    )
    parser.add_argument(
        "--english-dir",
        help="Destination folder for English PDFs in folder mode (default: ./translated_english)",
    )
    parser.add_argument(
        "--model",
        default="facebook/nllb-200-distilled-600M",
        help="HuggingFace seq2seq translation model ID",
    )
    parser.add_argument("--batch-size", type=int, default=32, help="Translation batch size")
    parser.add_argument(
        "--cache",
        help="Optional JSON translation cache path (defaults to .translation_cache.json in folder mode)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-translate even if the output PDF already exists",
    )
    args = parser.parse_args()

    in_path = Path(args.input_path).expanduser().resolve()
    out_path = Path(args.output).expanduser().resolve() if args.output else None
    langs = ["hi", "en"] if args.lang == "both" else [args.lang]

    if in_path.is_dir():
        base_out = out_path if out_path else in_path.parent
        hindi_dir = (
            Path(args.hindi_dir).expanduser().resolve()
            if args.hindi_dir
            else base_out / "translated_hindi"
        )
        english_dir = (
            Path(args.english_dir).expanduser().resolve()
            if args.english_dir
            else base_out / "translated_english"
        )
        cache_path = (
            Path(args.cache).expanduser().resolve()
            if args.cache
            else base_out / ".translation_cache.json"
        )
        translate_folder(
            input_dir=in_path,
            langs=langs,
            hindi_dir=hindi_dir,
            english_dir=english_dir,
            model_id=args.model,
            batch_size=args.batch_size,
            cache_path=cache_path,
            force=args.force,
        )
    else:
        cache_path = Path(args.cache).expanduser().resolve() if args.cache else None
        translate_pdf(
            input_path=in_path,
            langs=langs,
            output_path=out_path,
            model_id=args.model,
            batch_size=args.batch_size,
            cache_path=cache_path,
            force=True if not args.force else args.force,
        )


if __name__ == "__main__":
    main()
