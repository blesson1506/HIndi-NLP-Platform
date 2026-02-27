#!/usr/bin/env python3
"""
🇮🇳 Hindi NLP Corpus Dashboard — Streamlit
═══════════════════════════════════════════
Interactive analytics dashboard for the Hindi Wikipedia corpus.

Run with:
    /tmp/hindi_nlp_venv/bin/streamlit run dashboard.py
"""

import csv
import math
from collections import Counter
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ─── Config ──────────────────────────────────────────────────────
DATA_DIR = Path("output_hindi_nlp")
st.set_page_config(
    page_title="हिंदी NLP Dashboard",
    page_icon="🇮🇳",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS ──────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    .stApp { background-color: #0f1117; }
    .main .block-container { padding-top: 1rem; max-width: 1400px; }

    /* Header */
    .dashboard-header {
        background: linear-gradient(135deg, #1e1b4b 0%, #312e81 50%, #1e1b4b 100%);
        border-radius: 20px;
        padding: 30px 40px;
        margin-bottom: 24px;
        text-align: center;
        border: 1px solid #3730a3;
    }
    .dashboard-header h1 {
        font-size: 2.4em;
        font-weight: 800;
        background: linear-gradient(90deg, #e0e7ff, #c7d2fe, #a5b4fc);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 0;
    }
    .dashboard-header p {
        color: #8b8fa3;
        font-size: 1.1em;
        margin-top: 6px;
    }

    /* Metric cards */
    div[data-testid="stMetric"] {
        background: #1a1c23;
        border: 1px solid #2d303e;
        border-radius: 16px;
        padding: 20px;
        transition: transform 0.2s;
    }
    div[data-testid="stMetric"]:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 24px rgba(99,102,241,0.12);
    }
    div[data-testid="stMetric"] label { color: #8b8fa3 !important; text-transform: uppercase; font-size: 0.8em; letter-spacing: 0.5px; }
    div[data-testid="stMetric"] div[data-testid="stMetricValue"] { font-size: 1.8em; font-weight: 800; }

    /* Tabs */
    .stTabs [data-baseweb="tab-list"] { gap: 4px; background: #1a1c23; border-radius: 12px; padding: 4px; }
    .stTabs [data-baseweb="tab"] { border-radius: 8px; padding: 10px 20px; color: #8b8fa3; }
    .stTabs [aria-selected="true"] { background: #6366f1 !important; color: white !important; }

    /* Tables */
    .stDataFrame { border-radius: 12px; overflow: hidden; }

    /* Sidebar */
    section[data-testid="stSidebar"] { background: #1a1c23; }
    section[data-testid="stSidebar"] .stMarkdown h1 { font-size: 1.3em; }
</style>
""", unsafe_allow_html=True)


# ─── Data Loading (cached) ──────────────────────────────────────
@st.cache_data(ttl=300)
def load_unigrams():
    path = DATA_DIR / "frequencies" / "unigrams.csv"
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


@st.cache_data(ttl=300)
def load_bigrams(n=500):
    path = DATA_DIR / "frequencies" / "bigrams.csv"
    if not path.exists():
        return pd.DataFrame()
    rows = []
    with open(path, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for i, row in enumerate(reader):
            if i >= n:
                break
            rows.append(row)
    return pd.DataFrame(rows)


@st.cache_data(ttl=300)
def load_trigrams(n=200):
    path = DATA_DIR / "frequencies" / "trigrams.csv"
    if not path.exists():
        return pd.DataFrame()
    rows = []
    with open(path, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for i, row in enumerate(reader):
            if i >= n:
                break
            rows.append(row)
    return pd.DataFrame(rows)


@st.cache_data(ttl=300)
def load_stopwords():
    path = DATA_DIR / "frequencies" / "stopwords.csv"
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


@st.cache_data(ttl=300)
def load_corpus_stats():
    path = DATA_DIR / "processed" / "corpus.csv"
    if not path.exists():
        return {}
    total = 0
    token_counts = []
    with open(path, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            total += 1
            if "num_tokens" in row:
                token_counts.append(int(row["num_tokens"]))
    return {
        "total_sentences": total,
        "token_counts": token_counts,
        "avg_tokens": sum(token_counts) / max(len(token_counts), 1),
        "max_tokens": max(token_counts) if token_counts else 0,
        "min_tokens": min(token_counts) if token_counts else 0,
    }


@st.cache_data(ttl=300)
def load_sample_sentences(n=50):
    path = DATA_DIR / "processed" / "corpus.csv"
    if not path.exists():
        return pd.DataFrame()
    rows = []
    with open(path, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for i, row in enumerate(reader):
            if i >= n:
                break
            rows.append(row)
    return pd.DataFrame(rows)


def get_file_info():
    files = []
    if DATA_DIR.exists():
        for f in sorted(DATA_DIR.rglob("*.csv")):
            size = f.stat().st_size
            files.append({
                "File": str(f.relative_to(DATA_DIR)),
                "Size": f"{size/1024/1024:.1f} MB" if size > 1048576 else f"{size/1024:.1f} KB",
                "Bytes": size,
            })
    return pd.DataFrame(files)


# ─── Check data exists ──────────────────────────────────────────
if not DATA_DIR.exists():
    st.error(f"⚠️ Data directory `{DATA_DIR}` not found. Run the pipeline first:")
    st.code("python3 run_standalone.py --full", language="bash")
    st.stop()


# ─── Header ──────────────────────────────────────────────────────
st.markdown("""
<div class="dashboard-header">
    <h1>🇮🇳 हिंदी NLP कॉर्पस डैशबोर्ड</h1>
    <p>Hindi Wikipedia Corpus — Interactive Analytics</p>
</div>
""", unsafe_allow_html=True)

# ─── Load Data ───────────────────────────────────────────────────
unigrams = load_unigrams()
corpus_stats = load_corpus_stats()

# ─── Top Metrics ─────────────────────────────────────────────────
total_tokens = int(unigrams["frequency"].sum()) if not unigrams.empty else 0
vocab_size = len(unigrams) if not unigrams.empty else 0

col1, col2, col3, col4, col5, col6 = st.columns(6)
col1.metric("📝 Sentences", f"{corpus_stats.get('total_sentences', 0):,}")
col2.metric("🔤 Total Tokens", f"{total_tokens:,}")
col3.metric("📚 Vocabulary", f"{vocab_size:,}")
col4.metric("📏 Avg Tokens/Sent", f"{corpus_stats.get('avg_tokens', 0):.1f}")
col5.metric("📊 Max Sent Length", f"{corpus_stats.get('max_tokens', 0)}")
col6.metric("📈 Min Sent Length", f"{corpus_stats.get('min_tokens', 0)}")

st.divider()

# ─── Sidebar ─────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🛠️ Controls")

    st.markdown("### 🔍 Word Search")
    search_word = st.text_input("Search Hindi word", placeholder="e.g. भारत")

    if search_word and not unigrams.empty:
        match = unigrams[unigrams["token"].str.contains(search_word, na=False)]
        if not match.empty:
            for _, row in match.head(10).iterrows():
                rank = int(row["rank"])
                freq = int(row["frequency"])
                pct = freq / total_tokens * 100
                st.markdown(f"**{row['token']}** — Rank #{rank:,}, Freq: {freq:,} ({pct:.3f}%)")
        else:
            st.info("Word not found in corpus")

    st.divider()

    st.markdown("### 📁 Output Files")
    file_info = get_file_info()
    if not file_info.empty:
        total_size = file_info["Bytes"].sum()
        st.metric("Total Output Size", f"{total_size/1024/1024:.0f} MB")
        for _, row in file_info.iterrows():
            st.text(f"📄 {row['File']}  ({row['Size']})")

    st.divider()
    st.markdown("### ℹ️ About")
    st.markdown("""
    Built from **Hindi Wikipedia** dump.
    Zero API calls — 100% offline processing.
    """)


# ═══════════════════════════════════════════════════════════════
#  TABS
# ═══════════════════════════════════════════════════════════════
tab_overview, tab_words, tab_bigrams, tab_trigrams, tab_stopwords, tab_corpus = st.tabs([
    "📊 Overview", "🔤 Words", "🔗 Bigrams", "📐 Trigrams", "⛔ Stop Words", "📝 Corpus"
])


# ═══════════════════════════════════════════════════════════════
#  TAB: Overview
# ═══════════════════════════════════════════════════════════════
with tab_overview:
    if not unigrams.empty:
        col_left, col_right = st.columns(2)

        # ── Zipf's Law ───────────────────────────────────────
        with col_left:
            st.markdown("### 📈 Zipf's Law Distribution")
            zipf_data = unigrams.head(2000).copy()
            zipf_data["log_rank"] = zipf_data["rank"].apply(lambda x: math.log10(max(x, 1)))
            zipf_data["log_freq"] = zipf_data["frequency"].apply(lambda x: math.log10(max(x, 1)))

            fig_zipf = px.scatter(
                zipf_data, x="log_rank", y="log_freq",
                labels={"log_rank": "Log₁₀(Rank)", "log_freq": "Log₁₀(Frequency)"},
                color="log_freq",
                color_continuous_scale="Viridis",
                opacity=0.6,
            )
            fig_zipf.update_layout(
                template="plotly_dark",
                paper_bgcolor="#1a1c23", plot_bgcolor="#1a1c23",
                height=400, showlegend=False,
                coloraxis_showscale=False,
            )
            st.plotly_chart(fig_zipf, use_container_width=True)

        # ── Vocabulary Coverage ──────────────────────────────
        with col_right:
            st.markdown("### 📊 Vocabulary Coverage")
            coverage = []
            cumsum = 0
            for i, row in unigrams.head(500).iterrows():
                cumsum += int(row["frequency"])
                if (i + 1) % 10 == 0:
                    coverage.append({"Top N Words": i + 1, "Coverage %": round(cumsum / total_tokens * 100, 2)})
            cov_df = pd.DataFrame(coverage)

            fig_cov = px.area(
                cov_df, x="Top N Words", y="Coverage %",
                color_discrete_sequence=["#22d3ee"],
            )
            fig_cov.update_layout(
                template="plotly_dark",
                paper_bgcolor="#1a1c23", plot_bgcolor="#1a1c23",
                height=400,
            )
            st.plotly_chart(fig_cov, use_container_width=True)

        col_left2, col_right2 = st.columns(2)

        # ── Frequency Distribution ───────────────────────────
        with col_left2:
            st.markdown("### 📉 Word Frequency Distribution")
            bins = {"1": 0, "2-5": 0, "6-10": 0, "11-50": 0, "51-100": 0, "101-500": 0, "501-1K": 0, "1K+": 0}
            for _, row in unigrams.iterrows():
                f = int(row["frequency"])
                if f == 1: bins["1"] += 1
                elif f <= 5: bins["2-5"] += 1
                elif f <= 10: bins["6-10"] += 1
                elif f <= 50: bins["11-50"] += 1
                elif f <= 100: bins["51-100"] += 1
                elif f <= 500: bins["101-500"] += 1
                elif f <= 1000: bins["501-1K"] += 1
                else: bins["1K+"] += 1

            fig_freq = px.bar(
                x=list(bins.keys()), y=list(bins.values()),
                labels={"x": "Frequency Range", "y": "Number of Words"},
                color=list(bins.values()),
                color_continuous_scale="Plasma",
            )
            fig_freq.update_layout(
                template="plotly_dark",
                paper_bgcolor="#1a1c23", plot_bgcolor="#1a1c23",
                height=400, showlegend=False, coloraxis_showscale=False,
            )
            st.plotly_chart(fig_freq, use_container_width=True)

        # ── Sentence Length Distribution ──────────────────────
        with col_right2:
            st.markdown("### 📏 Sentence Length Distribution")
            if corpus_stats.get("token_counts"):
                tc = corpus_stats["token_counts"]
                sent_bins = {"1-5": 0, "6-10": 0, "11-15": 0, "16-20": 0, "21-30": 0, "31-50": 0, "50+": 0}
                for t in tc:
                    if t <= 5: sent_bins["1-5"] += 1
                    elif t <= 10: sent_bins["6-10"] += 1
                    elif t <= 15: sent_bins["11-15"] += 1
                    elif t <= 20: sent_bins["16-20"] += 1
                    elif t <= 30: sent_bins["21-30"] += 1
                    elif t <= 50: sent_bins["31-50"] += 1
                    else: sent_bins["50+"] += 1

                fig_sent = px.bar(
                    x=list(sent_bins.keys()), y=list(sent_bins.values()),
                    labels={"x": "Tokens per Sentence", "y": "Count"},
                    color=list(sent_bins.values()),
                    color_continuous_scale="Turbo",
                )
                fig_sent.update_layout(
                    template="plotly_dark",
                    paper_bgcolor="#1a1c23", plot_bgcolor="#1a1c23",
                    height=400, showlegend=False, coloraxis_showscale=False,
                )
                st.plotly_chart(fig_sent, use_container_width=True)

        # ── Word Length Distribution ─────────────────────────
        st.markdown("### 📐 Word Length Distribution (characters)")
        len_counts = Counter()
        for _, row in unigrams.iterrows():
            wlen = len(str(row["token"]))
            len_counts[wlen] += int(row["frequency"])
        len_df = pd.DataFrame(sorted(len_counts.items()), columns=["Character Length", "Total Frequency"])
        len_df = len_df[len_df["Character Length"] <= 20]

        fig_wlen = px.bar(
            len_df, x="Character Length", y="Total Frequency",
            color="Total Frequency", color_continuous_scale="Cividis",
        )
        fig_wlen.update_layout(
            template="plotly_dark",
            paper_bgcolor="#1a1c23", plot_bgcolor="#1a1c23",
            height=350, coloraxis_showscale=False,
        )
        st.plotly_chart(fig_wlen, use_container_width=True)


# ═══════════════════════════════════════════════════════════════
#  TAB: Words
# ═══════════════════════════════════════════════════════════════
with tab_words:
    if not unigrams.empty:
        st.markdown("### 🔤 Top Words — Frequency Analysis")

        top_n = st.slider("Show top N words", 10, 200, 50, key="word_slider")
        top_words = unigrams.head(top_n).copy()
        top_words["percentage"] = (top_words["frequency"] / total_tokens * 100).round(3)

        # Horizontal bar chart
        fig_top = px.bar(
            top_words.head(30).iloc[::-1],
            x="frequency", y="token",
            orientation="h",
            color="frequency",
            color_continuous_scale="Plasma",
            labels={"token": "Word (शब्द)", "frequency": "Frequency"},
        )
        fig_top.update_layout(
            template="plotly_dark",
            paper_bgcolor="#1a1c23", plot_bgcolor="#1a1c23",
            height=700, coloraxis_showscale=False,
            yaxis=dict(tickfont=dict(size=14)),
        )
        st.plotly_chart(fig_top, use_container_width=True)

        # Data table
        st.markdown("### 📋 Detailed Word Table")
        display_df = top_words[["rank", "token", "frequency", "percentage"]].copy()
        display_df.columns = ["Rank", "Word (शब्द)", "Frequency", "% of Corpus"]
        st.dataframe(
            display_df,
            use_container_width=True,
            height=500,
            hide_index=True,
        )


# ═══════════════════════════════════════════════════════════════
#  TAB: Bigrams
# ═══════════════════════════════════════════════════════════════
with tab_bigrams:
    bigrams = load_bigrams()
    if not bigrams.empty:
        bigrams["frequency"] = bigrams["frequency"].astype(int)
        bigrams["pmi"] = bigrams["pmi"].astype(float)

        st.markdown(f"### 🔗 Bigram Analysis — Top Word Pairs")

        view_mode = st.radio("Sort by", ["Frequency", "PMI Score"], horizontal=True, key="bi_sort")

        if view_mode == "PMI Score":
            display_bi = bigrams.sort_values("pmi", ascending=False).head(50)
        else:
            display_bi = bigrams.head(50)

        col_chart, col_table = st.columns([3, 2])

        with col_chart:
            fig_bi = px.bar(
                display_bi.head(25).iloc[::-1],
                x="frequency" if view_mode == "Frequency" else "pmi",
                y="bigram",
                orientation="h",
                color="frequency" if view_mode == "Frequency" else "pmi",
                color_continuous_scale="Viridis",
                labels={"bigram": "Bigram", "frequency": "Frequency", "pmi": "PMI"},
            )
            fig_bi.update_layout(
                template="plotly_dark",
                paper_bgcolor="#1a1c23", plot_bgcolor="#1a1c23",
                height=600, coloraxis_showscale=False,
                yaxis=dict(tickfont=dict(size=13)),
            )
            st.plotly_chart(fig_bi, use_container_width=True)

        with col_table:
            st.dataframe(
                display_bi[["bigram", "frequency", "pmi"]].rename(
                    columns={"bigram": "Bigram", "frequency": "Frequency", "pmi": "PMI"}
                ),
                use_container_width=True, height=600, hide_index=True,
            )


# ═══════════════════════════════════════════════════════════════
#  TAB: Trigrams
# ═══════════════════════════════════════════════════════════════
with tab_trigrams:
    trigrams = load_trigrams()
    if not trigrams.empty:
        trigrams["frequency"] = trigrams["frequency"].astype(int)

        st.markdown("### 📐 Trigram Analysis — Top 3-Word Sequences")

        top_tri_n = st.slider("Show top N trigrams", 10, 100, 30, key="tri_slider")
        display_tri = trigrams.head(top_tri_n)

        fig_tri = px.bar(
            display_tri.head(25).iloc[::-1],
            x="frequency", y="trigram",
            orientation="h",
            color="frequency",
            color_continuous_scale="Turbo",
            labels={"trigram": "Trigram", "frequency": "Frequency"},
        )
        fig_tri.update_layout(
            template="plotly_dark",
            paper_bgcolor="#1a1c23", plot_bgcolor="#1a1c23",
            height=600, coloraxis_showscale=False,
            yaxis=dict(tickfont=dict(size=13)),
        )
        st.plotly_chart(fig_tri, use_container_width=True)

        st.dataframe(
            display_tri[["trigram", "frequency"]].rename(
                columns={"trigram": "Trigram", "frequency": "Frequency"}
            ),
            use_container_width=True, height=400, hide_index=True,
        )


# ═══════════════════════════════════════════════════════════════
#  TAB: Stop Words
# ═══════════════════════════════════════════════════════════════
with tab_stopwords:
    stopwords = load_stopwords()
    if not stopwords.empty:
        curated = stopwords[stopwords["source"] == "curated"]
        statistical = stopwords[stopwords["source"] == "statistical"]

        st.markdown("### ⛔ Hindi Stop Words Analysis")

        col_m1, col_m2, col_m3 = st.columns(3)
        col_m1.metric("Total Stop Words", f"{len(stopwords):,}")
        col_m2.metric("📚 Curated (Base)", f"{len(curated):,}")
        col_m3.metric("📊 Statistical", f"{len(statistical):,}")

        # Pie chart
        col_pie, col_entropy = st.columns(2)
        with col_pie:
            st.markdown("#### Source Breakdown")
            fig_pie = px.pie(
                values=[len(curated), len(statistical)],
                names=["Curated", "Statistical"],
                color_discrete_sequence=["#6366f1", "#22d3ee"],
                hole=0.5,
            )
            fig_pie.update_layout(
                template="plotly_dark",
                paper_bgcolor="#1a1c23",
                height=350,
            )
            st.plotly_chart(fig_pie, use_container_width=True)

        with col_entropy:
            st.markdown("#### Top Words by Context Entropy")
            stopwords["entropy"] = stopwords["entropy"].astype(float)
            top_entropy = stopwords.nlargest(20, "entropy")
            fig_ent = px.bar(
                top_entropy.iloc[::-1],
                x="entropy", y="word",
                orientation="h",
                color="source",
                color_discrete_map={"curated": "#6366f1", "statistical": "#22d3ee"},
                labels={"word": "Word", "entropy": "Context Entropy"},
            )
            fig_ent.update_layout(
                template="plotly_dark",
                paper_bgcolor="#1a1c23", plot_bgcolor="#1a1c23",
                height=350,
            )
            st.plotly_chart(fig_ent, use_container_width=True)

        # Tag clouds
        st.markdown("#### 📚 Curated Stop Words")
        curated_words = curated["word"].tolist()
        st.markdown(
            " ".join([f'<span style="background:rgba(99,102,241,0.15);color:#a5b4fc;padding:4px 12px;'
                       f'border-radius:16px;margin:3px;display:inline-block;border:1px solid rgba(99,102,241,0.3);'
                       f'font-size:0.95em">{w}</span>' for w in curated_words]),
            unsafe_allow_html=True,
        )

        st.markdown("#### 📊 Statistical Stop Words (sample)")
        stat_words = statistical["word"].head(100).tolist()
        st.markdown(
            " ".join([f'<span style="background:rgba(34,211,238,0.15);color:#67e8f9;padding:4px 12px;'
                       f'border-radius:16px;margin:3px;display:inline-block;border:1px solid rgba(34,211,238,0.3);'
                       f'font-size:0.95em">{w}</span>' for w in stat_words]),
            unsafe_allow_html=True,
        )


# ═══════════════════════════════════════════════════════════════
#  TAB: Corpus
# ═══════════════════════════════════════════════════════════════
with tab_corpus:
    st.markdown("### 📝 Corpus Explorer")

    sample = load_sample_sentences(100)
    if not sample.empty:
        st.markdown("#### Sample Sentences from Corpus")

        if "num_tokens" in sample.columns:
            sample["num_tokens"] = sample["num_tokens"].astype(int)

        # Sentence length filter
        if "num_tokens" in sample.columns:
            min_len, max_len = st.slider(
                "Filter by sentence length (tokens)",
                int(sample["num_tokens"].min()),
                int(sample["num_tokens"].max()),
                (int(sample["num_tokens"].min()), int(sample["num_tokens"].max())),
                key="sent_filter",
            )
            filtered = sample[(sample["num_tokens"] >= min_len) & (sample["num_tokens"] <= max_len)]
        else:
            filtered = sample

        st.dataframe(
            filtered,
            use_container_width=True,
            height=500,
            hide_index=True,
        )

        st.markdown(f"Showing {len(filtered)} of {corpus_stats.get('total_sentences', 0):,} total sentences")

    # File info
    st.markdown("#### 📁 Generated Files")
    file_df = get_file_info()
    if not file_df.empty:
        total_bytes = file_df["Bytes"].sum()
        st.metric("Total Output Size", f"{total_bytes/1024/1024:.0f} MB")
        st.dataframe(file_df[["File", "Size"]], use_container_width=True, hide_index=True)


# ─── Footer ──────────────────────────────────────────────────────
st.divider()
st.markdown(
    '<p style="text-align:center;color:#8b8fa3;font-size:0.85em">'
    'Hindi NLP Platform • Built from हिंदी विकिपीडिया • Zero API Calls • 100% Offline'
    '</p>',
    unsafe_allow_html=True,
)
