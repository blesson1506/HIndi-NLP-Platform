"""
C.6 — POS & NER Demo (Streamlit interactive app).

Interactive UI for testing POS tagging and NER with annotation display.
"""
from __future__ import annotations

import json
from pathlib import Path

import streamlit as st


def run_demo():
    """Launch the POS/NER Streamlit demo."""
    st.set_page_config(page_title="Hindi POS & NER Demo", page_icon="🏷️", layout="wide")
    st.title("🏷️ Hindi POS Tagger & NER Demo")
    st.markdown("Enter Hindi text to see Part-of-Speech tags and Named Entities.")

    # Sidebar
    st.sidebar.header("Settings")
    mode = st.sidebar.selectbox("Mode", ["POS Tagging", "NER", "Both"])
    use_llm = st.sidebar.checkbox("Use LLM (teacher)", value=True)

    # Input
    text = st.text_area(
        "Enter Hindi text:",
        value="नरेंद्र मोदी ने नई दिल्ली में एक बैठक में भाग लिया।",
        height=100,
    )

    if st.button("Analyze", type="primary"):
        if not text.strip():
            st.warning("Please enter some text.")
            return

        col1, col2 = st.columns(2)

        if mode in ["POS Tagging", "Both"]:
            with col1:
                st.subheader("📝 POS Tags")
                try:
                    if use_llm:
                        from src.models.pos_tagger import llm_tag_sentence
                        tokens = llm_tag_sentence(text)
                    else:
                        from src.models.pos_tagger import predict_pos
                        tokens = predict_pos(text, "data/models/pos_tagger/best_model")

                    # Display as colored tags
                    tag_colors = {
                        "NN": "#4CAF50", "NNP": "#2196F3", "VM": "#FF5722",
                        "VAUX": "#FF9800", "JJ": "#9C27B0", "RB": "#795548",
                        "PSP": "#607D8B", "CC": "#00BCD4", "PRP": "#E91E63",
                    }
                    html = ""
                    for t in tokens:
                        word = t.get("word", "")
                        tag = t.get("pos", "UNK")
                        color = tag_colors.get(tag, "#9E9E9E")
                        conf = t.get("confidence", t.get("score", 0.0))
                        html += (
                            f'<span style="display:inline-block;margin:3px;padding:4px 8px;'
                            f'border-radius:4px;background:{color}22;border:1px solid {color}">'
                            f'{word} <small style="color:{color};font-weight:bold">{tag}</small>'
                            f'</span>'
                        )
                    st.markdown(html, unsafe_allow_html=True)

                    # Table view
                    st.dataframe([
                        {"Word": t.get("word"), "POS": t.get("pos", "UNK"),
                         "Confidence": f"{t.get('confidence', t.get('score', 0)):.2f}"}
                        for t in tokens
                    ])
                except Exception as e:
                    st.error(f"POS tagging error: {e}")

        if mode in ["NER", "Both"]:
            with col2:
                st.subheader("🏷️ Named Entities")
                try:
                    from src.models.ner_model import llm_extract_entities
                    entities = llm_extract_entities(text)

                    entity_colors = {
                        "PER": "#E91E63", "LOC": "#2196F3",
                        "ORG": "#4CAF50", "MISC": "#FF9800",
                    }

                    html = ""
                    for t in entities:
                        word = t.get("word", "")
                        tag = t.get("tag", "O")
                        if tag != "O":
                            etype = tag.split("-")[-1]
                            color = entity_colors.get(etype, "#9E9E9E")
                            html += (
                                f'<span style="display:inline-block;margin:2px;padding:3px 6px;'
                                f'border-radius:3px;background:{color}22;border:1px solid {color}">'
                                f'{word} <small style="color:{color}">[{etype}]</small></span>'
                            )
                        else:
                            html += f'<span style="margin:2px">{word}</span> '
                    st.markdown(html, unsafe_allow_html=True)

                    # Show only entities
                    ent_list = [t for t in entities if t.get("tag", "O") != "O"]
                    if ent_list:
                        st.dataframe([
                            {"Word": t["word"], "Type": t["tag"],
                             "Confidence": f"{t.get('confidence', 0):.2f}"}
                            for t in ent_list
                        ])
                except Exception as e:
                    st.error(f"NER error: {e}")


if __name__ == "__main__":
    run_demo()
