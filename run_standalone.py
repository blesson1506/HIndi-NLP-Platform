#!/usr/bin/env python3
"""
═══════════════════════════════════════════════════════════════════
  Hindi NLP Platform — Standalone Runner (ZERO dependencies)
═══════════════════════════════════════════════════════════════════

Runs the FULL corpus pipeline using ONLY Python standard library.
No pip install needed. Just run:

    python3 run_standalone.py

This will:
  1. Parse the Hindi Wikipedia XML dump
  2. Extract & clean Hindi sentences
  3. Tokenize all sentences
  4. Compute unigram/bigram/trigram frequencies
  5. Generate a stop words list
  6. Save everything as CSV/JSON files

Works with: Python 3.7+  |  No internet  |  No pip packages
═══════════════════════════════════════════════════════════════════
"""

import csv
import hashlib
import json
import math
import multiprocessing as mp
import os
import re
import sys
import time
import unicodedata
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

# ─── Configuration ───────────────────────────────────────────────
WIKI_DUMP = "hiwiki-20260201-pages-articles-multistream.xml"
OUTPUT_DIR = Path("output_hindi_nlp")
SAMPLE_SIZE = None  # Set to e.g. 500 for a quick test run, None for full
SHARD_SIZE = 50000
MIN_SENTENCE_LENGTH = 10
MAX_SENTENCE_LENGTH = 500
HINDI_RATIO_THRESHOLD = 0.6
MIN_NGRAM_FREQUENCY = 2
MAX_WORKERS = 4

# ─── Colors for terminal output ─────────────────────────────────
GREEN = "\033[92m"
BLUE = "\033[94m"
YELLOW = "\033[93m"
RED = "\033[91m"
BOLD = "\033[1m"
RESET = "\033[0m"


def log(msg, color=RESET):
    ts = time.strftime("%H:%M:%S")
    print(f"{BOLD}[{ts}]{RESET} {color}{msg}{RESET}")


# ═════════════════════════════════════════════════════════════════
#  STEP 1: Hindi Text Utilities
# ═════════════════════════════════════════════════════════════════

DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")

WIKI_MARKUP_RE = re.compile(
    r"\{\{[^}]*\}\}"
    r"|\[\[(?:File|Image|चित्र|फ़ाइल):[^\]]*\]\]"
    r"|\[\[[^\]]*\|"
    r"|\[\[|\]\]"
    r"|<ref[^>]*>.*?</ref>"
    r"|<[^>]+>"
    r"|\'{2,}"
    r"|={2,}[^=]+=*"
    r"|\*+\s*"
    r"|\|[^\n]*"
    r"|\{\||\|\}",
    re.DOTALL,
)
URL_RE = re.compile(r"https?://\S+")
CATEGORY_RE = re.compile(r"\[\[(?:श्रेणी|Category):[^\]]*\]\]")
MULTI_SPACE_RE = re.compile(r"\s+")
BOILERPLATE_RE = re.compile(
    r"^(इन्हें भी देखें|बाहरी कड़ियाँ|सन्दर्भ|टिप्पणियाँ|संदर्भ).*",
    re.MULTILINE,
)
CITATION_RE = re.compile(r"\[\d+\]")
PAREN_EN_RE = re.compile(r"\(.*?[a-zA-Z].*?\)")


def hindi_char_ratio(text):
    clean = text.replace(" ", "")
    if not clean:
        return 0.0
    return len(DEVANAGARI_RE.findall(text)) / len(clean)


def is_hindi_text(text, threshold=0.6):
    return hindi_char_ratio(text) >= threshold


def clean_text(text):
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\u200b", "").replace("\u200d", "").replace("\ufeff", "")
    text = CATEGORY_RE.sub("", text)
    text = URL_RE.sub("", text)
    text = WIKI_MARKUP_RE.sub("", text)
    text = BOILERPLATE_RE.sub("", text)
    text = CITATION_RE.sub("", text)
    text = PAREN_EN_RE.sub("", text)
    text = MULTI_SPACE_RE.sub(" ", text)
    return text.strip()


def split_sentences(text):
    parts = re.split(r"[।॥.!?]+", text)
    sentences = []
    for p in parts:
        p = p.strip()
        if len(p) >= MIN_SENTENCE_LENGTH:
            sentences.append(p)
    return sentences


def is_valid_sentence(s):
    if len(s) < MIN_SENTENCE_LENGTH or len(s) > MAX_SENTENCE_LENGTH:
        return False
    if not is_hindi_text(s, HINDI_RATIO_THRESHOLD):
        return False
    if len(s.split()) < 3:
        return False
    return True


# ═════════════════════════════════════════════════════════════════
#  STEP 2: Wiki XML Parser (streaming, memory-efficient)
# ═════════════════════════════════════════════════════════════════

NS = "{http://www.mediawiki.org/xml/export-0.11/}"
SKIP_PREFIXES = [
    "विकिपीडिया:", "सदस्य:", "सदस्य वार्ता:", "वार्ता:",
    "साँचा:", "श्रेणी:", "मीडियाविकि:", "सहायता:",
    "चित्र:", "MediaWiki:", "Wikipedia:", "User:",
    "Template:", "Category:", "Help:", "File:", "मॉड्यूल:",
]


def parse_wiki(xml_path, sample_size=None):
    """Stream-parse Wiki XML, yield (title, text) tuples."""
    log(f"Parsing: {xml_path} (sample={sample_size})", BLUE)
    count = 0

    for event, elem in ET.iterparse(str(xml_path), events=("end",)):
        if elem.tag != f"{NS}page":
            continue

        title_el = elem.find(f"{NS}title")
        redirect_el = elem.find(f"{NS}redirect")
        elem_clear = elem.clear  # grab reference before we need it

        if redirect_el is not None:
            elem_clear()
            continue

        title = title_el.text if title_el is not None else ""
        if any(title.startswith(p) for p in SKIP_PREFIXES):
            elem_clear()
            continue

        revision = elem.find(f"{NS}revision")
        if revision is None:
            elem_clear()
            continue
        text_el = revision.find(f"{NS}text")
        if text_el is None or not text_el.text:
            elem_clear()
            continue

        yield title, text_el.text
        count += 1
        elem_clear()

        if count % 5000 == 0:
            log(f"  Pages processed: {count:,}", BLUE)
        if sample_size and count >= sample_size:
            break

    log(f"  Total pages: {count:,}", GREEN)


# ═════════════════════════════════════════════════════════════════
#  STEP 3: Extract Sentences
# ═════════════════════════════════════════════════════════════════

def extract_sentences(xml_path, output_dir, sample_size=None):
    """Wiki XML → cleaned Hindi sentence CSV shards."""
    output_dir.mkdir(parents=True, exist_ok=True)
    all_sentences = []
    all_sources = []
    shard_idx = 0
    shard_paths = []

    for title, text in parse_wiki(xml_path, sample_size):
        cleaned = clean_text(text)
        for sent in split_sentences(cleaned):
            if is_valid_sentence(sent):
                all_sentences.append(sent)
                all_sources.append(title)

                if len(all_sentences) >= SHARD_SIZE:
                    path = save_csv_shard(all_sentences, all_sources, output_dir, shard_idx)
                    shard_paths.append(path)
                    shard_idx += 1
                    all_sentences.clear()
                    all_sources.clear()

    # Flush remaining
    if all_sentences:
        path = save_csv_shard(all_sentences, all_sources, output_dir, shard_idx)
        shard_paths.append(path)

    total = sum(count_csv_lines(p) for p in shard_paths)
    log(f"✓ Extracted {total:,} sentences in {len(shard_paths)} shards", GREEN)
    return shard_paths


def save_csv_shard(sentences, sources, directory, shard_idx):
    path = directory / f"raw_shard_{shard_idx:04d}.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["sentence", "source"])
        for s, src in zip(sentences, sources):
            writer.writerow([s, src])
    log(f"  Saved shard {shard_idx}: {len(sentences):,} sentences", BLUE)
    return path


def count_csv_lines(path):
    with open(path, encoding="utf-8") as f:
        return sum(1 for _ in f) - 1  # minus header


def load_all_sentences(raw_dir):
    """Load all sentences from CSV shards."""
    sentences = []
    for path in sorted(raw_dir.glob("*.csv")):
        with open(path, encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                sentences.append(row["sentence"])
    return sentences


# ═════════════════════════════════════════════════════════════════
#  STEP 4: Deduplication
# ═════════════════════════════════════════════════════════════════

def deduplicate(sentences):
    """Remove exact duplicates preserving order."""
    seen = set()
    unique = []
    for s in sentences:
        key = s.strip().lower()
        if key not in seen:
            seen.add(key)
            unique.append(s)
    log(f"  Dedup: {len(sentences):,} → {len(unique):,} unique", GREEN)
    return unique


# ═════════════════════════════════════════════════════════════════
#  STEP 5: Tokenizer
# ═════════════════════════════════════════════════════════════════

HINDI_TOKEN_RE = re.compile(r"[\u0900-\u097F]+|[^\s\u0900-\u097F]+")


def tokenize(sentence):
    """Tokenize Hindi text using regex-based Devanagari-aware splitting."""
    return [t for t in HINDI_TOKEN_RE.findall(sentence) if t.strip()]


def tokenize_corpus(sentences):
    """Tokenize all sentences, return list of token lists."""
    log(f"Tokenizing {len(sentences):,} sentences...", BLUE)
    tokenized = [tokenize(s) for s in sentences]
    total_tokens = sum(len(t) for t in tokenized)
    avg = total_tokens / max(len(tokenized), 1)
    log(f"  Total tokens: {total_tokens:,}  |  Avg: {avg:.1f}/sentence", GREEN)
    return tokenized


# ═════════════════════════════════════════════════════════════════
#  STEP 6: N-gram Frequencies
# ═════════════════════════════════════════════════════════════════

def count_ngrams(tokenized, n=1, min_freq=2):
    counter = Counter()
    for tokens in tokenized:
        for i in range(len(tokens) - n + 1):
            ngram = tuple(tokens[i: i + n])
            counter[ngram] += 1
    # Prune
    pruned = Counter({k: v for k, v in counter.items() if v >= min_freq})
    log(f"  {n}-grams: {len(counter):,} → {len(pruned):,} (freq≥{min_freq})", BLUE)
    return pruned


def compute_pmi(bigrams, unigrams, total_tokens):
    """Compute Pointwise Mutual Information for bigrams."""
    pmi = {}
    total_bi = sum(bigrams.values())
    for (w1, w2), freq in bigrams.items():
        p_xy = freq / total_bi
        p_x = unigrams.get((w1,), 0) / total_tokens
        p_y = unigrams.get((w2,), 0) / total_tokens
        if p_x > 0 and p_y > 0:
            pmi[(w1, w2)] = math.log2(p_xy / (p_x * p_y))
    return pmi


def save_ngrams(counter, path, n=1, pmi_scores=None):
    """Save n-grams to CSV."""
    items = counter.most_common()
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if n == 1:
            writer.writerow(["rank", "token", "frequency", "log_freq"])
            for rank, ((token,), freq) in enumerate(items, 1):
                writer.writerow([rank, token, freq, f"{math.log10(max(freq,1)):.4f}"])
        elif n == 2:
            writer.writerow(["word1", "word2", "bigram", "frequency", "pmi"])
            for (w1, w2), freq in items:
                pmi = pmi_scores.get((w1, w2), 0.0) if pmi_scores else 0.0
                writer.writerow([w1, w2, f"{w1} {w2}", freq, f"{pmi:.4f}"])
        elif n == 3:
            writer.writerow(["word1", "word2", "word3", "trigram", "frequency"])
            for (w1, w2, w3), freq in items:
                writer.writerow([w1, w2, w3, f"{w1} {w2} {w3}", freq])
    log(f"  Saved {len(items):,} {n}-grams → {path.name}", GREEN)


# ═════════════════════════════════════════════════════════════════
#  STEP 7: Stop Words (statistical)
# ═════════════════════════════════════════════════════════════════

BASE_STOPWORDS = {
    "है", "हैं", "था", "थी", "थे", "हो", "होता", "होती", "होते",
    "का", "की", "के", "को", "में", "से", "पर", "और", "या", "तथा",
    "वह", "यह", "इस", "उस", "जो", "कि", "भी", "ने", "एक",
    "हुए", "हुआ", "हुई", "कर", "करके", "अपने", "अपनी",
    "गया", "गई", "गए", "रहा", "रही", "रहे",
    "सकता", "सकती", "सकते", "लिए", "साथ", "बाद", "पहले",
    "नहीं", "न", "बहुत", "कुछ", "सब", "कई", "किसी",
    "तो", "ही", "इसलिए", "अगर", "जब", "तब",
    "इसके", "उनके", "जिसके", "उसके", "इनके",
    "किया", "दिया", "लिया", "रहे", "करते", "होने",
    "वे", "ये", "उन", "इन", "जिस", "जिन",
    "मैं", "हम", "तुम", "आप", "मेरा", "मेरी",
    "द्वारा", "लेकिन", "परन्तु", "अन्य", "सभी", "दो", "तीन",
    "एवं", "पूर्व", "दौरान", "बीच", "ऊपर", "नीचे",
}


def build_stopwords(unigrams, tokenized, output_path, percentile=95):
    """Build stop words using statistics: frequency + context entropy."""
    # Get frequency threshold
    freqs = sorted(unigrams.values())
    threshold_idx = int(len(freqs) * percentile / 100)
    threshold = freqs[threshold_idx] if threshold_idx < len(freqs) else freqs[-1]

    candidates = {k[0] for k, v in unigrams.items() if v >= threshold}

    # Context entropy
    right_ctx = defaultdict(Counter)
    for tokens in tokenized:
        for i, tok in enumerate(tokens):
            if tok in candidates and i + 1 < len(tokens):
                right_ctx[tok][tokens[i + 1]] += 1

    entropy_scores = {}
    for word, ctx in right_ctx.items():
        total = sum(ctx.values())
        if total > 0:
            entropy_scores[word] = -sum(
                (c / total) * math.log2(c / total) for c in ctx.values() if c > 0
            )

    max_ent = max(entropy_scores.values()) if entropy_scores else 1.0

    # Combine base + statistical
    all_stops = set(BASE_STOPWORDS)
    for w, ent in entropy_scores.items():
        if ent / max_ent >= 0.3:
            all_stops.add(w)

    # Save
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["word", "entropy", "source"])
        for w in sorted(all_stops):
            ent = entropy_scores.get(w, 0.0)
            src = "curated" if w in BASE_STOPWORDS else "statistical"
            writer.writerow([w, f"{ent:.4f}", src])

    log(f"✓ Stop words: {len(all_stops)} words → {output_path.name}", GREEN)
    return all_stops


# ═════════════════════════════════════════════════════════════════
#  STEP 8: Save Corpus
# ═════════════════════════════════════════════════════════════════

def save_corpus(sentences, tokenized, output_dir):
    """Save final corpus and tokenized data."""
    corpus_path = output_dir / "corpus.csv"
    with open(corpus_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["sentence_id", "sentence", "num_tokens"])
        for i, (sent, toks) in enumerate(zip(sentences, tokenized)):
            writer.writerow([i, sent, len(toks)])
    log(f"✓ Corpus saved: {len(sentences):,} sentences → {corpus_path.name}", GREEN)

    tok_path = output_dir / "tokenized.csv"
    with open(tok_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["sentence_id", "tokens"])
        for i, toks in enumerate(tokenized):
            writer.writerow([i, " ".join(toks)])
    log(f"✓ Tokenized: {len(tokenized):,} sentences → {tok_path.name}", GREEN)


# ═════════════════════════════════════════════════════════════════
#  STEP 9: Summary Statistics
# ═════════════════════════════════════════════════════════════════

def print_summary(sentences, tokenized, unigrams, bigrams, trigrams, stopwords):
    total_tokens = sum(len(t) for t in tokenized)
    vocab_size = len(unigrams)
    hapax = sum(1 for v in unigrams.values() if v == 1)

    print(f"\n{BOLD}{'═' * 60}{RESET}")
    print(f"{BOLD}{GREEN}  📊 Hindi NLP Pipeline — Results{RESET}")
    print(f"{BOLD}{'═' * 60}{RESET}")
    print(f"  Sentences:        {len(sentences):>12,}")
    print(f"  Total tokens:     {total_tokens:>12,}")
    print(f"  Vocabulary (V):   {vocab_size:>12,}")
    print(f"  Hapax legomena:   {hapax:>12,}  ({hapax/max(vocab_size,1)*100:.1f}%)")
    print(f"  Unique bigrams:   {len(bigrams):>12,}")
    print(f"  Unique trigrams:  {len(trigrams):>12,}")
    print(f"  Stop words:       {len(stopwords):>12,}")
    print(f"  Avg tokens/sent:  {total_tokens/max(len(sentences),1):>12.1f}")
    print()

    print(f"  {BOLD}Top 20 words:{RESET}")
    for i, ((token,), freq) in enumerate(unigrams.most_common(20), 1):
        bar = "█" * min(freq // (unigrams.most_common(1)[0][1] // 30 + 1), 30)
        print(f"    {i:>2}. {token:<15s}  {freq:>8,}  {bar}")

    print(f"\n  {BOLD}Top 10 bigrams (by PMI):{RESET}")
    bigram_items = sorted(bigrams.items(), key=lambda x: x[1], reverse=True)[:10]
    for (w1, w2), freq in bigram_items:
        print(f"      {w1} {w2:<25s}  {freq:>6,}")

    print(f"\n  {BOLD}Output files in {OUTPUT_DIR}/:{RESET}")
    for f in sorted(OUTPUT_DIR.rglob("*.csv")):
        size = f.stat().st_size
        if size > 1024 * 1024:
            size_str = f"{size / 1024 / 1024:.1f} MB"
        elif size > 1024:
            size_str = f"{size / 1024:.1f} KB"
        else:
            size_str = f"{size} B"
        print(f"      {f.relative_to(OUTPUT_DIR)}  ({size_str})")
    print(f"{BOLD}{'═' * 60}{RESET}\n")


# ═════════════════════════════════════════════════════════════════
#  MAIN
# ═════════════════════════════════════════════════════════════════

def main():
    start = time.time()
    sample = SAMPLE_SIZE

    # Parse args
    if "--sample-size" in sys.argv:
        idx = sys.argv.index("--sample-size")
        if idx + 1 < len(sys.argv):
            sample = int(sys.argv[idx + 1])
    if "--full" in sys.argv:
        sample = None

    print(f"\n{BOLD}{'═' * 60}{RESET}")
    print(f"{BOLD}{BLUE}  🇮🇳 Hindi NLP Platform — Standalone Pipeline{RESET}")
    print(f"{BOLD}{'═' * 60}{RESET}")
    print(f"  Source: {WIKI_DUMP}")
    print(f"  Mode:   {'FULL CORPUS' if sample is None else f'SAMPLE ({sample} pages)'}")
    print(f"  Output: {OUTPUT_DIR}/")
    print(f"{'═' * 60}\n")

    # Check source file
    xml_path = Path(WIKI_DUMP)
    if not xml_path.exists():
        log(f"ERROR: Wiki dump not found: {WIKI_DUMP}", RED)
        sys.exit(1)

    # Create output directories
    raw_dir = OUTPUT_DIR / "raw"
    freq_dir = OUTPUT_DIR / "frequencies"
    for d in [raw_dir, freq_dir, OUTPUT_DIR / "processed"]:
        d.mkdir(parents=True, exist_ok=True)

    # ── Step 1: Parse & Extract ──────────────────────────────────
    log("STEP 1/6: Parsing Wikipedia XML dump...", BOLD + BLUE)
    shard_paths = extract_sentences(xml_path, raw_dir, sample)

    # ── Step 2: Load & Deduplicate ───────────────────────────────
    log("STEP 2/6: Loading & deduplicating...", BOLD + BLUE)
    sentences = load_all_sentences(raw_dir)
    sentences = deduplicate(sentences)

    # ── Step 3: Tokenize ─────────────────────────────────────────
    log("STEP 3/6: Tokenizing corpus...", BOLD + BLUE)
    tokenized = tokenize_corpus(sentences)

    # ── Step 4: N-gram Frequencies ───────────────────────────────
    log("STEP 4/6: Computing n-gram frequencies...", BOLD + BLUE)
    unigrams = count_ngrams(tokenized, n=1, min_freq=MIN_NGRAM_FREQUENCY)
    bigrams = count_ngrams(tokenized, n=2, min_freq=MIN_NGRAM_FREQUENCY)
    trigrams = count_ngrams(tokenized, n=3, min_freq=MIN_NGRAM_FREQUENCY)

    total_tokens = sum(unigrams.values())
    pmi_scores = compute_pmi(bigrams, unigrams, total_tokens)

    save_ngrams(unigrams, freq_dir / "unigrams.csv", n=1)
    save_ngrams(bigrams, freq_dir / "bigrams.csv", n=2, pmi_scores=pmi_scores)
    save_ngrams(trigrams, freq_dir / "trigrams.csv", n=3)

    # ── Step 5: Stop Words ───────────────────────────────────────
    log("STEP 5/6: Building stop words list...", BOLD + BLUE)
    stopwords = build_stopwords(unigrams, tokenized, freq_dir / "stopwords.csv")

    # ── Step 6: Save Corpus ──────────────────────────────────────
    log("STEP 6/6: Saving processed corpus...", BOLD + BLUE)
    save_corpus(sentences, tokenized, OUTPUT_DIR / "processed")

    # ── Summary ──────────────────────────────────────────────────
    elapsed = time.time() - start
    log(f"Pipeline completed in {elapsed:.1f}s ({elapsed/60:.1f} min)", BOLD + GREEN)
    print_summary(sentences, tokenized, unigrams, bigrams, trigrams, stopwords)


if __name__ == "__main__":
    main()
