import streamlit as st
import fitz  # PyMuPDF
from transformers import pipeline
import pyttsx3
import os
import sqlite3
from sentence_transformers import SentenceTransformer, util
import re
from datetime import datetime
import json
import tempfile
from sklearn.feature_extraction.text import TfidfVectorizer
import numpy as np
import nltk
nltk.download('punkt', quiet=True)
from nltk.tokenize import sent_tokenize

# Optional TTS fallback
try:
    from gtts import gTTS
    GTTS_AVAILABLE = True
except Exception:
    GTTS_AVAILABLE = False

# --- Page config (only once, at top) ---
st.set_page_config(page_title="Insurance Policy AI Agent", page_icon="🛡️", layout="wide")

# --- Styling (kept your original style) ---
st.markdown(
    """
    <style>
    .stApp {
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
    }
    .aurora {
        position: fixed;
        top: 0;
        left: 0;
        height: 100%;
        width: 100%;
        z-index: -1;
        background: radial-gradient(ellipse at top left, #e0c3fc, transparent),
                    radial-gradient(ellipse at bottom right, #8ec5fc, transparent),
                    radial-gradient(ellipse at center, #a8edea33, transparent);
        animation: moveAurora 15s ease-in-out infinite;
        background-blend-mode: screen;
        opacity: 0.3;
        filter: blur(80px);
    }
    @keyframes moveAurora {
        0% { transform: scale(1) translate(0px, 0px); }
        50% { transform: scale(1.2) translate(20px, -30px); }
        100% { transform: scale(1) translate(0px, 0px); }
    }
    .policy-card {
        background: rgba(255, 255, 255, 0.9);
        backdrop-filter: blur(10px);
        border-radius: 15px;
        padding: 20px;
        margin: 10px 0;
        border: 1px solid rgba(0, 0, 0, 0.1);
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        color: #333;
    }
    .risk-high { 
        background: rgba(255, 82, 82, 0.15); 
        border-left: 4px solid #ff5252; 
        padding: 10px;
        border-radius: 5px;
        margin: 5px 0;
        color: #d32f2f;
    }
    .risk-medium { 
        background: rgba(255, 193, 7, 0.15); 
        border-left: 4px solid #ffc107; 
        padding: 10px;
        border-radius: 5px;
        margin: 5px 0;
        color: #f57c00;
    }
    .risk-low { 
        background: rgba(76, 175, 80, 0.15); 
        border-left: 4px solid #4caf50; 
        padding: 10px;
        border-radius: 5px;
        margin: 5px 0;
        color: #2e7d32;
    }
    .recommendation-positive {
        background: rgba(76, 175, 80, 0.2);
        border-radius: 10px;
        padding: 15px;
        border: 2px solid #4caf50;
        color: #1b5e20;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    .recommendation-neutral {
        background: rgba(255, 243, 205, 0.9);
        border-radius: 10px;
        padding: 15px;
        border: 2px solid #ffca28;
        color: #6a4a00;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    .recommendation-negative {
        background: rgba(255, 82, 82, 0.2);
        border-radius: 10px;
        padding: 15px;
        border: 2px solid #ff5252;
        color: #b71c1c;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    .stButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    .stButton > button:hover {
        box-shadow: 0 6px 8px rgba(0, 0, 0, 0.15);
        transform: translateY(-2px);
    }
    </style>
    <div class="aurora"></div>
    """,
    unsafe_allow_html=True
)

# --- Robust model loader with error logging ---
@st.cache_resource
def load_models():
    """Return (qa_pipeline, summarizer_pipeline_or_None, embedding_model, model_errors)"""
    errors = {}
    qa = None
    summarizer = None
    embed = None

    # QA pipeline
    try:
        qa = pipeline("question-answering", model="distilbert-base-cased-distilled-squad", device=-1)
    except Exception as e:
        errors['qa'] = str(e)
        try:
            # fallback try another common model
            qa = pipeline("question-answering", model="deepset/roberta-base-squad2", device=-1)
        except Exception as e2:
            errors['qa_fallback'] = str(e2)
            qa = None

    # Summarizer pipeline - try a couple of known models but record any exception
    summarizer_candidates = [
        "sshleifer/distilbart-cnn-12-6",
        "facebook/bart-large-cnn",
    ]
    for m in summarizer_candidates:
        try:
            summarizer = pipeline("summarization", model=m, device=-1, truncation=True)
            errors['summarizer_loaded'] = m
            break
        except Exception as e:
            errors[f'summarizer_{m}'] = str(e)
            summarizer = None

    # Embedding
    try:
        embed = SentenceTransformer('all-MiniLM-L6-v2')
    except Exception as e:
        errors['embedding'] = str(e)
        embed = None

    return qa, summarizer, embed, errors

with st.spinner("🔄 Loading AI models... (this may take time)"):
    qa_pipeline, summarizer, embedding_model, model_errors = load_models()

# store errors for inspection in session_state (so we can show them in sidebar)
st.session_state['model_errors'] = model_errors or {}

# Model status display
# show model status and any short errors
model_status = []
model_status.append("✅ QA" if qa_pipeline else "❌ QA")
model_status.append("✅ Summarizer" if summarizer else "❌ Summarizer")
model_status.append("✅ Similarity" if embedding_model else "❌ Similarity")
st.sidebar.info(f"**Models Status:** {' | '.join(model_status)}")

# If there were errors, show them collapsed so you can debug
if st.session_state.get('model_errors'):
    with st.sidebar.expander("Model load details / errors (click to view)"):
        for k, v in st.session_state['model_errors'].items():
            st.write(f"**{k}**: {v}")

# === PDF Reading (safer) ===
def read_pdf(file):
    try:
        # Reset file pointer and read bytes
        file.seek(0)
        data = file.read()
        doc = fitz.open(stream=data, filetype="pdf")
        text = ""
        for page in doc:
            text += page.get_text()
        return text
    except Exception as e:
        st.error(f"Failed to read PDF: {e}")
        return ""

# --- Robust chunker for long docs ---
def make_chunks(text, chunk_size=1000, overlap=200, max_chunks=None):
    chunks = []
    start = 0
    L = len(text)
    while start < L:
        end = min(start + chunk_size, L)
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start += chunk_size - overlap
        if max_chunks and len(chunks) >= max_chunks:
            break
    return chunks

# === Extract Important Dates (improved error handling) ===
def extract_important_dates(text):
    date_patterns = [
        r'(?:policy\s+)?(?:effective|start|commencement)\s+date[:\s]*(\d{1,2}[\/\-\.]\d{1,2}[\/\-\.]\d{2,4})',
        r'(?:expiry|expiration|end|maturity)\s+date[:\s]*(\d{1,2}[\/\-\.]\d{1,2}[\/\-\.]\d{2,4})',
        r'(?:renewal)\s+date[:\s]*(\d{1,2}[\/\-\.]\d{1,2}[\/\-\.]\d{2,4})',
        r'(?:claim\s+)?(?:deadline|due)\s+date[:\s]*(\d{1,2}[\/\-\.]\d{1,2}[\/\-\.]\d{2,4})',
        r'(?:premium\s+)?(?:payment|due)\s+date[:\s]*(\d{1,2}[\/\-\.]\d{1,2}[\/\-\.]\d{2,4})',
    ]
    important_dates = {}
    text_lower = text.lower()
    try:
        for pattern in date_patterns:
            matches = re.findall(pattern, text_lower, re.IGNORECASE)
            for match in matches:
                p = pattern.lower()
                if 'effective' in p or 'start' in p or 'commencement' in p:
                    important_dates['Policy Start Date'] = match
                elif 'expiry' in p or 'expiration' in p or 'end' in p or 'maturity' in p:
                    important_dates['Policy End Date'] = match
                elif 'renewal' in p:
                    important_dates['Renewal Date'] = match
                elif 'claim' in p or 'deadline' in p:
                    important_dates['Claim Deadline'] = match
                elif 'premium' in p or 'payment' in p:
                    important_dates['Premium Due Date'] = match
    except Exception as e:
        st.warning(f"Date extraction encountered an error: {e}")
    return important_dates

def extractive_summary(text, max_sentences=5):
    """Simple extractive summarizer: rank sentences by TF-IDF score."""
    try:
        sentences = [s.strip() for s in sent_tokenize(text) if len(s.strip()) > 10]
        if len(sentences) <= max_sentences:
            return " ".join(sentences)
        # build TF-IDF over sentences
        vect = TfidfVectorizer(stop_words='english', max_df=0.9)
        X = vect.fit_transform(sentences)
        # sentence score = sum of TF-IDF values
        scores = X.sum(axis=1).A1
        top_idx = np.argsort(scores)[-max_sentences:][::-1]
        top_idx_sorted = sorted(top_idx)  # keep original ordering for readability
        summary = " ".join([sentences[i] for i in top_idx_sorted])
        return summary
    except Exception as e:
        # safe fallback: first N chars
        return text[:600] + ("..." if len(text) > 600 else "")

# === Identify Risk Points (keeps original keywords but safer) ===
def identify_risk_points(text):
    risk_keywords = {
        'high_risk': [
            'exclusions', 'not covered', 'pre-existing conditions', 'waiting period',
            'deductible', 'co-payment', 'limitations', 'restrictions', 'penalties',
            'cancellation', 'non-refundable', 'age limit', 'geographic restrictions'
        ],
        'medium_risk': [
            'subject to approval', 'medical examination required', 'documentation required',
            'proof of income', 'annual limit', 'sub-limits', 'depreciation',
            'claim settlement ratio', 'network hospitals only'
        ],
        'low_risk': [
            'guaranteed renewal', 'no medical examination', 'cashless treatment',
            'worldwide coverage', 'lifetime renewability', 'no age limit',
            'immediate coverage', 'restoration benefit'
        ]
    }

    risk_points = {'high': [], 'medium': [], 'low': []}
    text_lower = text.lower()
    try:
        for risk_level, keywords in risk_keywords.items():
            for keyword in keywords:
                idx = text_lower.find(keyword)
                if idx != -1:
                    start = max(0, idx - 100)
                    end = min(len(text), idx + len(keyword) + 100)
                    context = text[start:end].strip()
                    if risk_level == 'high_risk':
                        risk_points['high'].append(f"⚠️ {keyword.title()}: {context[:150]}...")
                    elif risk_level == 'medium_risk':
                        risk_points['medium'].append(f"⚡ {keyword.title()}: {context[:150]}...")
                    else:
                        risk_points['low'].append(f"✅ {keyword.title()}: {context[:150]}...")
    except Exception as e:
        st.warning(f"Risk detection error: {e}")
    return risk_points

# === Generate Policy Recommendation (unchanged logic but safer) ===
def generate_recommendation(text, risk_points):
    high_risks = len(risk_points['high'])
    medium_risks = len(risk_points['medium'])
    low_risks = len(risk_points['low'])

    total_risks = high_risks + medium_risks
    total_benefits = low_risks

    risk_score = (high_risks * 3) + (medium_risks * 2) - (low_risks * 1)

    coverage_patterns = [
        r'sum\s+(?:insured|assured)[:\s]*(?:rs\.?\s*)?(\d+(?:,\d+)*(?:\.\d+)?)',
        r'coverage\s+amount[:\s]*(?:rs\.?\s*)?(\d+(?:,\d+)*(?:\.\d+)?)',
        r'premium[:\s]*(?:rs\.?\s*)?(\d+(?:,\d+)*(?:\.\d+)?)'
    ]

    financial_info = []
    for pattern in coverage_patterns:
        try:
            matches = re.findall(pattern, text.lower())
            financial_info.extend(matches)
        except Exception:
            continue

    if risk_score <= 0 and total_benefits >= 3:
        recommendation = "RECOMMENDED ✅"
        reason = f"This policy shows strong benefits ({total_benefits} positive factors) with minimal risks ({total_risks} risk factors). Good value proposition."
        recommendation_type = "positive"
    elif risk_score <= 3 and total_benefits >= 2:
        recommendation = "CONDITIONALLY RECOMMENDED ⚖️"
        reason = f"This policy has moderate risk-benefit balance. Consider the {high_risks} high-risk and {medium_risks} medium-risk factors before deciding."
        recommendation_type = "neutral"
    else:
        recommendation = "NOT RECOMMENDED ❌"
        reason = f"This policy has significant risks ({high_risks} high-risk factors) that outweigh the benefits. Consider alternatives."
        recommendation_type = "negative"

    return {
        'recommendation': recommendation,
        'reason': reason,
        'type': recommendation_type,
        'risk_score': risk_score,
        'financial_info': financial_info
    }

# === Text-to-Speech with fallback to gTTS when pyttsx3 fails on servers ===
def speak_text(text):
    try:
        engine = pyttsx3.init()
        engine.setProperty('rate', 150)
        engine.setProperty('volume', 0.9)
        engine.say(text)
        engine.runAndWait()
    except Exception as e:
        st.warning(f"pyttsx3 speak failed: {e}")
        if GTTS_AVAILABLE:
            try:
                tts = gTTS(text)
                with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as tf:
                    tts.save(tf.name)
                    with open(tf.name, "rb") as f:
                        st.audio(f.read(), format="audio/mp3")
                os.remove(tf.name)
            except Exception as ge:
                st.error(f"gTTS fallback also failed: {ge}")
        else:
            st.warning("No audio backend available (pyttsx3/gTTS).")

def save_audio(text, filename="policy_analysis.mp3"):
    # Try pyttsx3 first (local). If it fails, try gTTS if available.
    try:
        engine = pyttsx3.init()
        engine.setProperty('rate', 150)
        # save_to_file sometimes requires a filename path - use absolute path
        abspath = os.path.abspath(filename)
        engine.save_to_file(text, abspath)
        engine.runAndWait()
        return abspath if os.path.exists(abspath) else None
    except Exception as e:
        st.warning(f"pyttsx3 save failed: {e}")
        if GTTS_AVAILABLE:
            try:
                tts = gTTS(text)
                with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as tf:
                    tts.save(tf.name)
                    # move to desired filename
                    abspath = os.path.abspath(filename)
                    os.replace(tf.name, abspath)
                    return abspath
            except Exception as ge:
                st.error(f"gTTS save failed: {ge}")
                return None
        else:
            st.warning("No gTTS available to fallback to.")
            return None

# === SQLite Database Setup ===
@st.cache_resource
def init_database():
    conn = sqlite3.connect("insurance_policies.db", check_same_thread=False)
    cursor = conn.cursor()
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS policy_analyses (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            policy_name TEXT,
            summary TEXT,
            important_dates TEXT,
            risk_points TEXT,
            recommendation TEXT,
            content TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    conn.commit()
    return conn, cursor

conn, cursor = init_database()

# === Main UI ===
st.title("🛡️ Insurance Policy AI Agent")
st.markdown("### *Intelligent Policy Analysis with Voice Assistance*")

# Sidebar: previous analyses list
# --- Improved Sidebar: compact scrollable list + search selectbox ---
with st.sidebar:
    st.header("📋 Previous Analyses")

    # fetch list once
    try:
        cursor.execute('SELECT id, policy_name, created_at FROM policy_analyses ORDER BY created_at DESC')
        all_analyses = cursor.fetchall()
    except Exception as e:
        st.warning(f"Could not fetch previous analyses: {e}")
        all_analyses = []   

    # Searchable selectbox for large lists
    if all_analyses:
        names = [f"{row[1]} ({row[2].split(' ')[0]})" for row in all_analyses]
        chosen = st.selectbox("Search / jump to analysis", options=["(recent)"] + names, index=0)
        if chosen and chosen != "(recent)":
            # find id
            idx = names.index(chosen)
            analysis_id = all_analyses[idx][0]
            st.session_state['show_previous'] = analysis_id

        # show a neat scrollable list of the latest N items as cards
        max_show = 6
        with st.expander(f"Recent ({min(len(all_analyses), max_show)})"):
            st.markdown(
                """
                <style>
                .side-scroll { max-height: 420px; overflow-y: auto; padding-right: 6px; }
                .side-card {
                    background: linear-gradient(135deg, #6a11cb 0%, #2575fc 100%);
                    color: white;
                    padding: 10px;
                    border-radius: 8px;
                    margin-bottom: 8px;
                    box-shadow: 0 2px 6px rgba(0,0,0,0.12);
                }
                .side-card button { background: transparent; color: white; border: none; font-weight:bold; text-align:left; width:100%; }
                </style>
                <div class="side-scroll">
                """, unsafe_allow_html=True)

            for i, (aid, pname, created_at) in enumerate(all_analyses[:max_show]):
                # use small button
                if st.button(f"📄 {pname[:28]}...  •  {created_at.split(' ')[0]}", key=f"prev_{aid}"):
                    st.session_state['show_previous'] = aid

            st.markdown("</div>", unsafe_allow_html=True)
    else:
        st.info("No previous analyses saved yet.")


uploaded_file = st.file_uploader("📤 Upload Insurance Policy PDF", type="pdf")

if uploaded_file:
    with st.spinner("🔍 Analyzing insurance policy..."):
        policy_text = read_pdf(uploaded_file)
        if not policy_text:
            st.error("No text extracted from PDF. Please upload a valid PDF and try again.")
            st.stop()

        policy_name = uploaded_file.name.replace('.pdf', '')

        # SUMMARY (robust chunking + summarizer fallback)
        # SUMMARY (try pipeline, else extractive fallback)
        st.subheader("📋 Policy Summary")
        final_summary = ""
        if summarizer:
            try:
                chunks = make_chunks(policy_text, chunk_size=1000, overlap=200, max_chunks=6)
                summaries = []
                for chunk in chunks:
                    if len(chunk.strip()) > 50:
                        out = summarizer(chunk, max_length=150, min_length=30, do_sample=False, truncation=True)
                        # handle possible output formats
                        if isinstance(out, list):
                            outtxt = out[0].get('summary_text') or out[0].get('generated_text') or str(out[0])
                        else:
                            outtxt = str(out)
                        summaries.append(outtxt.strip())
                final_summary = " ".join(summaries)
                # condense final summary if too long
                if len(final_summary) > 600 and summarizer:
                    try:
                        final_pass = summarizer(final_summary, max_length=200, min_length=50, do_sample=False, truncation=True)
                        if isinstance(final_pass, list):
                            final_summary = final_pass[0].get('summary_text') or final_pass[0].get('generated_text') or final_summary
                    except Exception:
                        pass
            except Exception as e:
                st.warning(f"Model summarizer failed at runtime: {e} — using extractive fallback.")
                final_summary = extractive_summary(policy_text, max_sentences=6)
        else:
            final_summary = extractive_summary(policy_text, max_sentences=6)

        st.markdown(f'<div class="policy-card">{final_summary}</div>', unsafe_allow_html=True)


        # Important dates
        st.subheader("📅 Important Dates")
        important_dates = extract_important_dates(policy_text)
        if important_dates:
            for k, v in important_dates.items():
                st.info(f"**{k}:** {v}")
        else:
            st.warning("No specific dates found in the policy text.")

        # Risk analysis
        st.subheader("⚠️ Risk Analysis")
        risk_points = identify_risk_points(policy_text)

        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown("#### 🔴 High Risk Factors")
            if risk_points['high']:
                for risk in risk_points['high'][:8]:
                    st.markdown(f'<div class="risk-high">{risk}</div>', unsafe_allow_html=True)
            else:
                st.success("No high-risk factors identified!")

        with col2:
            st.markdown("#### 🟡 Medium Risk Factors")
            if risk_points['medium']:
                for risk in risk_points['medium'][:8]:
                    st.markdown(f'<div class="risk-medium">{risk}</div>', unsafe_allow_html=True)
            else:
                st.info("No medium-risk factors identified!")

        with col3:
            st.markdown("#### 🟢 Positive Factors")
            if risk_points['low']:
                for benefit in risk_points['low'][:8]:
                    st.markdown(f'<div class="risk-low">{benefit}</div>', unsafe_allow_html=True)
            else:
                st.warning("Limited positive factors identified.")

        # Recommendation (fix UI for neutral)
        st.subheader("🎯 AI Recommendation")
        recommendation = generate_recommendation(policy_text, risk_points)
        rec_type = recommendation.get('type', 'negative')

        if rec_type == 'positive':
            st.markdown(f'<div class="recommendation-positive"><h3>{recommendation["recommendation"]}</h3><p>{recommendation["reason"]}</p></div>', unsafe_allow_html=True)
        elif rec_type == 'neutral':
            st.markdown(f'<div class="recommendation-neutral"><h3>{recommendation["recommendation"]}</h3><p>{recommendation["reason"]}</p></div>', unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="recommendation-negative"><h3>{recommendation["recommendation"]}</h3><p>{recommendation["reason"]}</p></div>', unsafe_allow_html=True)

        # Similar policies using embeddings (note: this re-encodes stored content; for large DBs store embeddings)
        if embedding_model is not None:
            try:
                current_embedding = embedding_model.encode(policy_text[:2000], convert_to_tensor=True)
                cursor.execute('SELECT content, policy_name, summary, recommendation FROM policy_analyses')
                stored_policies = cursor.fetchall()

                similar_policies = []
                for content, name, summary, rec in stored_policies:
                    if content:
                        try:
                            stored_embedding = embedding_model.encode(content[:2000], convert_to_tensor=True)
                            similarity = util.pytorch_cos_sim(current_embedding, stored_embedding).item()
                            if similarity >= 0.75:
                                similar_policies.append((name, summary, rec, similarity))
                        except Exception:
                            continue

                if similar_policies:
                    st.subheader("📊 Similar Policies Previously Analyzed")
                    for name, summary, rec, similarity in similar_policies[:3]:
                        with st.expander(f"📄 {name} (Similarity: {similarity:.1%})"):
                            st.write(f"**Summary:** {summary}")
                            try:
                                rec_json = json.loads(rec)
                                st.write(f"**Previous Recommendation:** {rec_json.get('recommendation', 'N/A')}")
                            except Exception:
                                st.write(f"**Previous Recommendation:** {rec}")
            except Exception as e:
                st.warning(f"Similarity search failed: {e}")

        # Audio features (listen and generate file)
        st.subheader("🔊 Audio Summary")
        audio_text = f"Policy Analysis Summary. {final_summary[:500]} Key Risk Factors: {len(risk_points['high'])} high risk, {len(risk_points['medium'])} medium risk factors identified. Recommendation: {recommendation['recommendation']}. {recommendation['reason']}"

        col1, col2 = st.columns(2)
        with col1:
            if st.button("🎤 Listen to Analysis"):
                speak_text(audio_text)

        with col2:
            if st.button("💾 Generate Audio for Download"):
                audio_path = save_audio(audio_text, filename=f"{policy_name}_analysis.mp3")
                if audio_path:
                    st.success("Audio file generated!")
                    try:
                        with open(audio_path, "rb") as audio_file:
                            st.download_button(
                                label="📥 Download Audio File",
                                data=audio_file.read(),
                                file_name=os.path.basename(audio_path),
                                mime="audio/mp3"
                            )
                    except Exception as e:
                        st.error(f"Could not prepare download: {e}")
                else:
                    st.error("Audio generation failed. Check server audio backend or permissions.")

        # Save to database (limit content size)
        try:
            cursor.execute('''
                INSERT INTO policy_analyses 
                (policy_name, summary, important_dates, risk_points, recommendation, content) 
                VALUES (?, ?, ?, ?, ?, ?)
            ''', (
                policy_name,
                final_summary,
                json.dumps(important_dates),
                json.dumps(risk_points),
                json.dumps(recommendation),
                policy_text[:5000]  # limit to first 5000 chars
            ))
            conn.commit()
            st.success("✅ Analysis saved for future reference!")
        except Exception as e:
            st.error(f"Database error while saving analysis: {e}")

        # Interactive Q&A
        st.subheader("❓ Ask Questions About This Policy")
        question = st.text_input("Enter your question about the insurance policy:")

        if question and question.strip():
            if qa_pipeline is not None:
                try:
                    with st.spinner("🤔 Analyzing your question..."):
                        # Use chunked context if policy is large
                        context = policy_text[:4000]  # reasonable slice for QA
                        result = qa_pipeline(question=question, context=context)
                        answer = result.get('answer') or result.get('text') or str(result)
                        st.info(f"**Answer:** {answer}")
                        if st.button("🔊 Listen to Answer"):
                            speak_text(answer)
                except Exception as e:
                    st.warning(f"QA pipeline failed, falling back to keyword search: {e}")
                    # keyword fallback
                    context_lower = policy_text.lower()
                    found = False
                    for kw in question.lower().split():
                        if len(kw) > 3 and kw in context_lower:
                            idx = context_lower.find(kw)
                            start = max(0, idx - 150)
                            end = min(len(policy_text), idx + 150)
                            st.markdown(f"Found relevant text: *...{policy_text[start:end]}...*")
                            found = True
                            break
                    if not found:
                        st.warning("No relevant text found for your query.")
            else:
                st.warning("Question answering is not available (model not loaded).")

# Show previous analysis if requested
if 'show_previous' in st.session_state:
    try:
        analysis_id = st.session_state['show_previous']
        cursor.execute('SELECT * FROM policy_analyses WHERE id = ?', (analysis_id,))
        prev_data = cursor.fetchone()
        if prev_data:
            st.subheader(f"📋 Previous Analysis: {prev_data[1]}")
            st.write(f"**Summary:** {prev_data[2]}")
            if prev_data[3]:
                try:
                    dates = json.loads(prev_data[3])
                    st.write("**Important Dates:**", dates)
                except Exception:
                    st.write("**Important Dates:**", prev_data[3])
            if prev_data[5]:
                try:
                    rec = json.loads(prev_data[5])
                    st.write(f"**Recommendation:** {rec.get('recommendation', prev_data[5])}")
                    st.write(f"**Reason:** {rec.get('reason', '')}")
                except Exception:
                    st.write(f"**Recommendation:** {prev_data[5]}")
    except Exception as e:
        st.warning(f"Could not load previous analysis: {e}")
    finally:
        if 'show_previous' in st.session_state:
            del st.session_state['show_previous']
