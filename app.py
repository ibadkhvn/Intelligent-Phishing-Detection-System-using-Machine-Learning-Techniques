"""
app.py - PhishLens: explainable phishing-email detection dashboard
Run with:   python -m streamlit run app.py

Needs (created by train_pipeline.py):  results/models/phishing_model.joblib,
results/term_weights.joblib, results/metrics_table.csv, results/*.csv, results/figures/*.png
"""
import html as html_lib
import json
import random
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from text_utils import CUE_LEXICON, clean_text

st.set_page_config(page_title="PhishLens - Explainable phishing detection",
                   page_icon="🛡️", layout="wide")

try:
    import plotly.graph_objects as go
except ImportError:
    st.error("This dashboard needs Plotly. Run:  python -m pip install plotly   and refresh the page.")
    st.stop()

# =============================================================== CONFIG (edit me)
TEAM = [
    {"name": "Sakina Aftab", "role": "Group leader", "focus": "Data cleaning, EDA and TF-IDF features",
     "enroll": "02-134241-090"},
    {"name": "Rameen Zahid", "role": "Modelling", "focus": "Training, tuning and evaluation of four models",
     "enroll": "02-134241-074"},
    {"name": "M Ibad Ur Rehman Khan", "role": "Explainability and dashboard",
     "focus": "SHAP, LIME and this Streamlit app", "enroll": "02-134241-004"},
]
COURSE = "Machine Learning Lab (AIL-301)  ·  BS (CS)-6A  ·  Fall 2026"
SCHOOL = "Bahria University, Karachi Campus"
INSTRUCTORS = "Course instructor: Sir Adnan  ·  Lab instructor: Sadaf Zehra"

# Numbers from our own cleaning run (see the training log). Update if you re-clean the data.
CLEANING_FUNNEL = [("Emails in dataset", 18650), ("After removing missing", 18634),
                   ("After removing very short", 18088), ("After removing duplicates", 17091)]
CLASS_COUNTS = {"Safe": 10663, "Phishing": 6428}

EASTER_EGG_LINES = [
    "Sir Adnan: the test set was touched exactly once. We promise.",
    "Fun fact: the majority-class baseline scored 47.9%. We did slightly better.",
    "Hyperparameters tuned with 5-fold cross-validation and an unreasonable amount of chai.",
    "Requesting 2.5 / 2.5 marks, but only if the confusion matrix agrees.",
    "No emails were harmed. Several were flagged for exclamation marks.",
]

SAMPLES = {
    "phish": ("URGENT: Your account has been suspended\n\nDear customer,\n\nWe detected unusual activity on your "
              "account. To avoid permanent suspension you must verify your password and bank details within 24 "
              "hours.\n\nClick here to verify now: http://secure-login-verify.example.com/account\n\n"
              "Thank you,\nSecurity Team"),
    "safe": ("Subject: notes from yesterday\n\nHi,\n\nThanks for your time yesterday. I have attached the notes "
             "from our meeting. Let me know if you would like to change anything before we send them to the "
             "rest of the group.\n\nBest regards,\nSam"),
}

# =============================================================== paths and loaders
BASE = Path(__file__).resolve().parent
RES = BASE / "results"
FIG = RES / "figures"

INK, PAPER, MUTED, LINE = "#14213D", "#FAF7F2", "#566075", "#E4DED3"
ACCENT, SAFE, WARN = "#C8402B", "#2F7D5B", "#B7791F"
NEUTRAL_WORDS = {"urltoken", "emailtoken"}  # dataset quirk: never paint these as "safe"


@st.cache_resource(show_spinner=False)
def load_model():
    p = RES / "models" / "phishing_model.joblib"
    return joblib.load(p) if p.exists() else None


@st.cache_resource(show_spinner=False)
def load_weights():
    p = RES / "term_weights.joblib"
    return joblib.load(p) if p.exists() else {}


@st.cache_data(show_spinner=False)
def load_csv(name):
    p = RES / name
    return pd.read_csv(p) if p.exists() else None


@st.cache_data(show_spinner=False)
def load_meta():
    p = RES / "models" / "model_info.json"
    return json.loads(p.read_text()) if p.exists() else {}


# =============================================================== styling
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,500;9..144,600&family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500&display=swap');
:root{--ink:#14213D;--paper:#FAF7F2;--muted:#566075;--line:#E4DED3;--accent:#C8402B;--safe:#2F7D5B;--warn:#B7791F;}
.stApp{background:var(--paper);}
header[data-testid="stHeader"]{background:var(--paper);}
.block-container{padding-top:2.2rem;padding-bottom:3rem;max-width:1180px;}
.stApp,.stApp p,.stApp li,.stApp label,.stApp textarea,.stApp input,.stApp td,.stApp th{
  font-family:'IBM Plex Sans',system-ui,-apple-system,'Segoe UI',sans-serif;}
.stApp h1,.stApp h2,.stApp h3,.stApp h4{font-family:'Fraunces',Georgia,'Times New Roman',serif;
  font-weight:600;letter-spacing:-0.01em;color:var(--ink);}
.stApp h2{font-size:1.65rem;margin-top:1.6rem;}
.stApp h3{font-size:1.2rem;}
a{color:var(--ink);}
img{max-width:100%;}

/* hero */
.eyebrow{font-family:'IBM Plex Mono',ui-monospace,monospace;font-size:.78rem;letter-spacing:.08em;
  text-transform:uppercase;color:var(--muted);margin:0 0 .9rem 0;}
.hero{font-family:'Fraunces',Georgia,serif;font-weight:600;font-size:clamp(2.2rem,4.6vw,3.6rem);
  line-height:1.08;letter-spacing:-0.02em;color:var(--ink);margin:0 0 1.1rem 0;}
.hero em{font-style:italic;color:var(--accent);}
.lede{font-size:1.1rem;line-height:1.6;color:var(--muted);max-width:34rem;margin:0 0 1.4rem 0;}
.pagehead h1{font-size:2.3rem;margin-bottom:.2rem;}
.pagehead p{color:var(--muted);font-size:1.05rem;max-width:44rem;margin-top:0;}

/* specimen card */
.specimen{background:#fff;border:1px solid var(--line);border-radius:14px;padding:1.2rem 1.4rem;
  box-shadow:0 1px 0 rgba(20,33,61,.04),0 12px 30px -18px rgba(20,33,61,.25);}
.spec-label{font-family:'IBM Plex Mono',monospace;font-size:.72rem;letter-spacing:.08em;text-transform:uppercase;
  color:var(--muted);margin-bottom:.7rem;}
.spec-subject{font-weight:600;border-bottom:1px solid var(--line);padding-bottom:.6rem;margin-bottom:.8rem;}
.spec-body{line-height:1.75;font-size:.98rem;}
.spec-foot{display:flex;align-items:center;gap:.7rem;margin-top:1rem;padding-top:.8rem;border-top:1px solid var(--line);
  color:var(--muted);font-size:.9rem;}

/* highlights */
mark.hl-bad{background:rgba(200,64,43,var(--a,.4));color:var(--ink);padding:0 .15em;border-radius:3px;}
mark.hl-good{background:rgba(47,125,91,var(--a,.3));color:var(--ink);padding:0 .15em;border-radius:3px;}
.emailbox{background:#fff;border:1px solid var(--line);border-radius:12px;padding:1rem 1.2rem;line-height:1.75;
  white-space:pre-wrap;word-wrap:break-word;max-height:380px;overflow-y:auto;font-size:.95rem;}
.legend{font-size:.85rem;color:var(--muted);margin:.5rem 0 0 0;}

/* badges */
.badge{display:inline-flex;align-items:center;gap:.45rem;border-radius:999px;padding:.28rem .8rem;font-weight:600;font-size:.85rem;}
.badge::before{content:"";width:.5rem;height:.5rem;border-radius:50%;background:currentColor;}
.badge-high{background:#F7DDD7;color:#8F2A1A;}
.badge-med{background:#F6E7BE;color:#6F4A00;}
.badge-low{background:#D5EADF;color:#1E5A41;}

/* cards and tiles */
.card{background:#fff;border:1px solid var(--line);border-radius:14px;padding:1.2rem 1.4rem;height:100%;}
.card h4{margin:0 0 .4rem 0;font-size:1.05rem;}
.card p{color:var(--muted);margin:0;line-height:1.55;font-size:.95rem;}
.step-no{font-family:'IBM Plex Mono',monospace;font-size:.8rem;color:var(--accent);font-weight:500;margin-bottom:.35rem;}
.stat{border-top:2px solid var(--ink);padding-top:.7rem;}
.stat-num{font-family:'Fraunces',Georgia,serif;font-size:2.4rem;font-weight:600;line-height:1.05;color:var(--ink);}
.stat-label{color:var(--muted);font-size:.9rem;margin-top:.25rem;}
.person{background:#fff;border:1px solid var(--line);border-radius:14px;padding:1.1rem 1.3rem;height:100%;}
.person .nm{font-family:'Fraunces',Georgia,serif;font-size:1.25rem;font-weight:600;margin:0;}
.person .rl{color:var(--accent);font-weight:600;font-size:.85rem;margin:.1rem 0 .5rem 0;}
.person .fc{color:var(--muted);font-size:.93rem;margin:0 0 .6rem 0;line-height:1.5;}
.person .en{font-family:'IBM Plex Mono',monospace;font-size:.75rem;color:var(--muted);}
.verdict{background:#fff;border:1px solid var(--line);border-left-width:6px;border-radius:12px;padding:1rem 1.2rem;margin-bottom:.4rem;}
.verdict .big{font-family:'Fraunces',Georgia,serif;font-size:1.5rem;font-weight:600;margin:.4rem 0 0 0;}
.placeholder{border:1.5px dashed var(--line);border-radius:14px;padding:2.4rem 1.4rem;text-align:center;color:var(--muted);background:rgba(255,255,255,.5);}
.explain{background:#fff;border:1px solid var(--line);border-radius:12px;padding:1.1rem 1.3rem;}
.explain p{margin:.2rem 0 .6rem 0;line-height:1.65;}
.footer{margin-top:3rem;padding-top:1rem;border-top:1px solid var(--line);color:var(--muted);font-size:.85rem;}

/* controls */
.stApp [data-testid="stBaseButton-primary"],.stApp button[kind="primary"]{border-radius:10px;font-weight:600;padding:.55rem 1.3rem;}
.stApp [data-testid="stBaseButton-secondary"],.stApp button[kind="secondary"]{border-radius:10px;border:1px solid var(--line);background:#fff;}
.stApp textarea{border-radius:10px;font-size:.97rem;line-height:1.55;}
[data-testid="stMetric"]{background:#fff;border:1px solid var(--line);border-radius:12px;padding:.9rem 1.1rem;}
[data-testid="stMetricValue"]{font-family:'Fraunces',Georgia,serif;}
</style>
"""


def inject_css():
    st.markdown(CSS, unsafe_allow_html=True)


def style_fig(fig, height=360, legend=True):
    fig.update_layout(
        height=height, margin=dict(l=10, r=10, t=40, b=10),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="IBM Plex Sans, system-ui, sans-serif", color=INK, size=13),
        showlegend=legend, legend=dict(orientation="h", y=-0.18),
    )
    fig.update_xaxes(gridcolor=LINE, zerolinecolor=LINE)
    fig.update_yaxes(gridcolor=LINE, zerolinecolor=LINE)
    return fig


def show_html_file(path, height=520):
    """Embed one of our own LIME html files (st.iframe on new Streamlit, components.html on old)."""
    if hasattr(st, "iframe"):
        st.iframe(path, height=height)
    else:
        components.html(path.read_text(encoding="utf-8"), height=height, scrolling=True)


def page_head(title, sub):
    st.markdown(f'<div class="pagehead"><h1>{title}</h1><p>{sub}</p></div>', unsafe_allow_html=True)


def footer(easter_egg=False):
    st.markdown(f'<div class="footer">PhishLens  ·  {COURSE}  ·  {SCHOOL}</div>', unsafe_allow_html=True)
    if easter_egg:
        try:
            clicked = st.button("v1.0", type="tertiary", key="egg")
        except TypeError:  # older Streamlit without tertiary buttons
            clicked = st.button("v1.0", key="egg")
        if clicked:
            st.toast(random.choice(EASTER_EGG_LINES), icon="🎓")


# =============================================================== analysis helpers
def risk_level(p):
    if p >= 0.70:
        return "high", "High risk", ACCENT
    if p >= 0.30:
        return "med", "Medium risk", WARN
    return "low", "Low risk", SAFE


def predict_prob(text):
    model = load_model()
    return float(model.predict_proba([clean_text(text)])[0][1])


def highlight(raw, weights, limit=6000):
    """Return (html, {word: weight}) - words the Logistic Regression weights link to phishing/safe."""
    shown = raw[:limit]
    vals = np.abs(np.array(list(weights.values()))) if weights else np.array([1.0])
    thr, scale = float(np.percentile(vals, 60)), float(np.percentile(vals, 95)) or 1.0
    out, contrib = [], {}
    for tok in re.findall(r"\s+|\S+", shown):
        if tok.isspace():
            out.append(tok)
            continue
        best, bw = None, 0.0
        for w in clean_text(tok).split():
            wt = weights.get(w)
            if wt is not None and abs(wt) > abs(bw):
                best, bw = w, wt
        esc = html_lib.escape(tok)
        if best and abs(bw) >= thr and not (bw < 0 and best in NEUTRAL_WORDS):
            a = 0.2 + 0.55 * min(1.0, abs(bw) / scale)
            cls = "hl-bad" if bw > 0 else "hl-good"
            out.append(f'<mark class="{cls}" style="--a:{a:.2f}" title="{html_lib.escape(best)}">{esc}</mark>')
            contrib[best] = bw
        else:
            out.append(esc)
    note = "" if len(raw) <= limit else "\n\n[... text truncated for display ...]"
    return "".join(out) + note, contrib


def find_cues(raw):
    words = clean_text(raw).split()
    return {cat: [w for w in words if w in vocab] for cat, vocab in CUE_LEXICON.items()}


def plain_language(p, contrib, cues, n_words):
    level = risk_level(p)[1].lower()
    parts = [f"The model gives this email a <b>{p:.0%}</b> chance of being phishing ({level})."]
    pos = [w for w, v in sorted(contrib.items(), key=lambda x: -x[1]) if v > 0][:4]
    neg = [w for w, v in sorted(contrib.items(), key=lambda x: x[1]) if v < 0][:3]
    if pos:
        parts.append("Words pushing it towards phishing: " + ", ".join(f"<b>{w}</b>" for w in pos) + ".")
    if neg and p < 0.5:
        parts.append("Words pulling it towards safe: " + ", ".join(f"<b>{w}</b>" for w in neg) + ".")
    found = {c: h for c, h in cues.items() if h and c != "link/format"}
    if found:
        bits = [f"{c} ({', '.join(sorted(set(h))[:3])})" for c, h in found.items()]
        parts.append("It also uses classic social-engineering language: " + "; ".join(bits) + ".")
    elif p >= 0.5:
        parts.append("No obvious pressure tactics were found, but the overall wording matches phishing "
                     "emails the model learned from.")
    if n_words < 15:
        parts.append("<b>This text is very short</b>, so the prediction is less reliable.")
    parts.append("<i>This is decision support, not a verdict. Do not click links or share passwords; verify "
                 "the sender through another channel.</i>")
    return "".join(f"<p>{x}</p>" for x in parts)


@st.cache_data(show_spinner=False, max_entries=20)
def run_lime(text):
    from lime.lime_text import LimeTextExplainer
    model = load_model()

    def fn(texts):
        return model.predict_proba([clean_text(t) for t in texts])

    exp = LimeTextExplainer(class_names=["Safe", "Phishing"], random_state=42).explain_instance(
        text[:3000], fn, num_features=10, num_samples=600)
    return exp.as_list()


def gauge(p):
    _, _, color = risk_level(p)
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=p * 100,
        number=dict(suffix="%", font=dict(size=46, family="Fraunces, Georgia, serif", color=INK)),
        gauge=dict(
            axis=dict(range=[0, 100], tickvals=[0, 30, 70, 100], tickcolor=MUTED),
            bar=dict(color=INK, thickness=0.22), borderwidth=0,
            steps=[dict(range=[0, 30], color="#CFE5D9"), dict(range=[30, 70], color="#F3E2B3"),
                   dict(range=[70, 100], color="#F0C4BB")],
            threshold=dict(line=dict(color=color, width=5), thickness=0.85, value=p * 100)),
        domain=dict(x=[0, 1], y=[0, 1])))
    fig.update_layout(height=220, margin=dict(l=20, r=20, t=20, b=0), paper_bgcolor="rgba(0,0,0,0)",
                      font=dict(family="IBM Plex Sans, system-ui, sans-serif"))
    return fig


def bar_h(labels, values, colors, title, xtitle, key_height=320):
    fig = go.Figure(go.Bar(x=values, y=labels, orientation="h", marker_color=colors,
                           hovertemplate="%{y}: %{x:.2f}<extra></extra>"))
    fig.update_layout(title=dict(text=title, font=dict(size=15)), xaxis_title=xtitle,
                      yaxis=dict(autorange="reversed"))
    return style_fig(fig, key_height, legend=False)


# =============================================================== PAGE: Home
def page_home():
    meta, df = load_meta(), load_csv("metrics_table.csv")
    left, right = st.columns([1.15, 1], gap="large")
    with left:
        st.markdown('<p class="eyebrow">Machine Learning Lab  ·  Fall 2026</p>', unsafe_allow_html=True)
        st.markdown('<h1 class="hero">Phishing leaves clues.<br><em>PhishLens</em> shows you where.</h1>',
                    unsafe_allow_html=True)
        st.markdown('<p class="lede">Paste an email and get a phishing risk score, the exact words and phrases '
                    'that raised suspicion, and a plain-language explanation of why. No black box.</p>',
                    unsafe_allow_html=True)
        c1, c2 = st.columns([1, 1.2])
        with c1:
            if st.button("Analyze an email", type="primary"):
                st.switch_page(PAGE_ANALYZE)
        with c2:
            st.page_link(PAGE_PERF, label="See how well it works", icon=":material/arrow_forward:")
    with right:
        st.markdown("""
<div class="specimen">
  <div class="spec-label">Illustration  ·  what an analysis looks like</div>
  <div class="spec-subject">Action required: account suspended</div>
  <div class="spec-body">Dear customer, we noticed <mark class="hl-bad" style="--a:.35">unusual activity</mark> on
  your account. You must <mark class="hl-bad" style="--a:.6">verify</mark> your
  <mark class="hl-bad" style="--a:.75">password</mark> <mark class="hl-bad" style="--a:.55">immediately</mark> or
  your account will be <mark class="hl-bad" style="--a:.6">suspended</mark>.
  <mark class="hl-bad" style="--a:.7">Click</mark> the link below to continue.</div>
  <div class="spec-foot"><span class="badge badge-high">High risk</span><span>Highlighted words drive the score</span></div>
</div>""", unsafe_allow_html=True)

    # headline numbers (real values from the training run)
    st.write("")
    f1 = rec = auc = n = None
    if df is not None and meta.get("selected_model") in set(df["Model"]):
        row = df[df["Model"] == meta["selected_model"]].iloc[0]
        f1, rec, auc = row["Test weighted F1"], row["Phishing recall"], row["ROC-AUC"]
        n = meta.get("n_train", 0) + meta.get("n_test", 0)
    tiles = [(f"{f1:.1%}" if f1 is not None else "n/a", "Weighted F1 on the held-out test set"),
             (f"{rec:.1%}" if rec is not None else "n/a", "Phishing emails caught (recall)"),
             (f"{auc:.3f}" if auc is not None else "n/a", "ROC-AUC"),
             (f"{n:,}" if n else "n/a", "Unique emails after cleaning")]
    for col, (num, label) in zip(st.columns(4, gap="large"), tiles):
        col.markdown(f'<div class="stat"><div class="stat-num">{num}</div><div class="stat-label">{label}</div></div>',
                     unsafe_allow_html=True)

    st.markdown("## How it works")
    steps = [("01", "Paste", "Drop in the text of any email. Nothing is stored."),
             ("02", "Clean", "HTML, links and addresses are masked; words are lemmatized and turned into TF-IDF features."),
             ("03", "Score", "A tuned classifier, chosen by 5-fold cross-validation, outputs a phishing probability."),
             ("04", "Explain", "Influential words are highlighted, and SHAP and LIME show why the score came out that way.")]
    for col, (no, t, d) in zip(st.columns(4, gap="medium"), steps):
        col.markdown(f'<div class="card"><div class="step-no">{no}</div><h4>{t}</h4><p>{d}</p></div>',
                     unsafe_allow_html=True)

    st.markdown("## The team")
    for col, m in zip(st.columns(3, gap="medium"), TEAM):
        col.markdown(f'<div class="person"><p class="nm">{m["name"]}</p><p class="rl">{m["role"]}</p>'
                     f'<p class="fc">{m["focus"]}</p><span class="en">{m["enroll"]}</span></div>',
                     unsafe_allow_html=True)
    st.markdown(f'<p class="legend" style="margin-top:.9rem">{COURSE}  ·  {SCHOOL}<br>{INSTRUCTORS}</p>',
                unsafe_allow_html=True)
    footer(easter_egg=True)


# =============================================================== PAGE: Analyze
def _set_sample(kind):
    st.session_state.email_text = SAMPLES[kind]
    st.session_state.analyzed_text = None


def _clear():
    st.session_state.email_text = ""
    st.session_state.analyzed_text = None


def page_analyze():
    page_head("Analyze an email", "Paste the text of an email. The model returns a risk score and shows which "
              "words and phrases drove it.")
    model, weights = load_model(), load_weights()
    if model is None:
        st.error("Model file not found. Run `python train_pipeline.py --data Phishing_Email.csv` first so "
                 "`results/models/phishing_model.joblib` exists.")
        return
    st.session_state.setdefault("email_text", "")
    st.session_state.setdefault("analyzed_text", None)

    col_in, col_out = st.columns([1.05, 1], gap="large")
    with col_in:
        st.text_area("Email text", key="email_text", height=300,
                     placeholder="Paste the email body here (English text only)...")
        b1, b2, b3, b4 = st.columns([1.25, 1, 1, 0.8])
        analyze = b1.button("Analyze email", type="primary")
        b2.button("Try phishing", on_click=_set_sample, args=("phish",))
        b3.button("Try safe", on_click=_set_sample, args=("safe",))
        b4.button("Clear", on_click=_clear)
        if analyze:
            if st.session_state.email_text.strip():
                st.session_state.analyzed_text = st.session_state.email_text.strip()
            else:
                st.warning("Paste an email first, or use one of the examples.")
        st.caption("Your text is only used for this prediction and is not saved.")

    text = st.session_state.analyzed_text
    with col_out:
        if not text:
            st.markdown('<div class="placeholder"><b>Results appear here</b><br>Paste an email and press '
                        '"Analyze email", or try one of the examples.</div>', unsafe_allow_html=True)
        else:
            p = predict_prob(text)
            key, label, color = risk_level(p)
            pred = "Phishing" if p >= 0.5 else "Safe"
            st.markdown(f'<div class="verdict" style="border-left-color:{color}"><span class="badge badge-{key}">'
                        f'{label}</span><p class="big">Model prediction: {pred}</p></div>', unsafe_allow_html=True)
            st.plotly_chart(gauge(p), key="gauge")
            st.caption("Green under 30%  ·  amber 30-70%  ·  red over 70% probability of phishing.")

    if not text:
        footer()
        return

    # ---------- details
    hl_html, contrib = highlight(text, weights)
    cues = find_cues(text)
    n_words = len(text.split())

    st.markdown("## Why this verdict")
    st.markdown(f'<div class="explain">{plain_language(p, contrib, cues, n_words)}</div>', unsafe_allow_html=True)

    st.write("")
    c1, c2 = st.columns([1.1, 1], gap="large")
    with c1:
        st.markdown("### Highlighted email")
        st.markdown(f'<div class="emailbox">{hl_html}</div>', unsafe_allow_html=True)
        st.markdown('<p class="legend"><mark class="hl-bad" style="--a:.5">red</mark> pushes towards phishing  ·  '
                    '<mark class="hl-good" style="--a:.4">green</mark> pushes towards safe  ·  stronger colour = '
                    'stronger influence. Based on the Logistic Regression word weights.</p>', unsafe_allow_html=True)
    with c2:
        st.markdown("### Most influential words")
        if contrib:
            mx = max(abs(v) for v in weights.values()) or 1
            top_pos = sorted([(w, v) for w, v in contrib.items() if v > 0], key=lambda x: -x[1])[:6]
            top_neg = sorted([(w, v) for w, v in contrib.items() if v < 0], key=lambda x: x[1])[:6]
            items = top_pos + top_neg
            st.plotly_chart(bar_h([w for w, _ in items], [v / mx * 100 for _, v in items],
                                  [ACCENT if v > 0 else SAFE for _, v in items], "",
                                  "Relative influence (red = phishing, green = safe)"), key="influence")
        else:
            st.info("No strongly weighted words found in this text.")

    st.markdown("### Social-engineering cues")
    cc1, cc2 = st.columns([1, 1], gap="large")
    cats = list(CUE_LEXICON)
    counts = [len(cues[c]) for c in cats]
    with cc1:
        fig = go.Figure(go.Bar(x=counts, y=[c.title() for c in cats], orientation="h", marker_color=INK))
        fig.update_layout(yaxis=dict(autorange="reversed"), xaxis_title="Cue words found")
        st.plotly_chart(style_fig(fig, 260, legend=False), key="cues")
    with cc2:
        shown = False
        for c in cats:
            if cues[c]:
                shown = True
                st.markdown(f"**{c.title()}**: " + ", ".join(sorted(set(cues[c]))))
        if not shown:
            st.write("No cue words from our urgency, threat, reward or credential lists were found.")
        st.caption("Cue words are hints, not proof. Normal emails use words like 'account' and 'update' too.")

    with st.expander("Deeper explanation with LIME (takes a few seconds)"):
        if st.button("Run LIME on this email"):
            try:
                with st.spinner("Perturbing the email and re-scoring it..."):
                    lime_list = run_lime(text)
                st.session_state.lime_result = (text, lime_list)
            except Exception as e:
                st.error(f"LIME could not run ({type(e).__name__}). Install it with: python -m pip install lime")
        res = st.session_state.get("lime_result")
        if res and res[0] == text:
            ws = sorted(res[1], key=lambda x: x[1])
            st.plotly_chart(bar_h([w for w, _ in ws], [v for _, v in ws],
                                  [ACCENT if v > 0 else SAFE for _, v in ws], "LIME word contributions",
                                  "Contribution to the phishing probability"), key="lime")
            st.caption("LIME removes words at random and watches how the final model's score changes. "
                       "Positive (red) = pushes towards phishing.")
    footer()


# =============================================================== PAGE: Performance
def grouped_bar(df, cols, ymin, title, key):
    palette = [INK, ACCENT, "#6B7A99", SAFE]
    fig = go.Figure()
    for c, colr in zip(cols, palette):
        fig.add_bar(name=c, x=df["Model"], y=df[c], marker_color=colr,
                    text=df[c].map(lambda v: f"{v:.3f}"), textposition="outside", textfont=dict(size=10),
                    cliponaxis=False)
    fig.update_layout(barmode="group", title=dict(text=title, font=dict(size=15)),
                      yaxis=dict(range=[ymin, 1.01]))
    st.plotly_chart(style_fig(fig, 400), key=key)


def page_perf():
    page_head("Model performance", "Four algorithms were tuned with 5-fold stratified cross-validation and "
              "compared once on a held-out test set.")
    df, meta = load_csv("metrics_table.csv"), load_meta()
    if df is None:
        st.error("results/metrics_table.csv not found. Run train_pipeline.py first.")
        return
    sel = meta.get("selected_model")
    models = df[df["Model"] != "Majority baseline"].copy()
    if sel in set(df["Model"]):
        r = df[df["Model"] == sel].iloc[0]
        st.markdown(f"**Selected model: {sel}** (best cross-validation score)")
        for col, (lab, val) in zip(st.columns(4), [
                ("Weighted F1", r["Test weighted F1"]), ("Phishing precision", r["Phishing precision"]),
                ("Phishing recall", r["Phishing recall"]), ("ROC-AUC", r["ROC-AUC"])]):
            col.metric(lab, f"{val:.4f}")
        if meta.get("test_weighted_f1") is not None:
            st.caption(f"The saved model is the final fitted version (weighted F1 {meta['test_weighted_f1']:.4f} "
                       f"on the test set). Probability calibration can change scores by a few thousandths.")

    t1, t2, t3, t4 = st.tabs(["Comparison", "Errors", "Overfitting check", "Confusion matrices and ROC"])
    with t1:
        grouped_bar(models, ["Test weighted F1", "Phishing precision", "Phishing recall", "ROC-AUC"],
                    0.94, "Test-set metrics (axis starts at 0.94 to make differences visible)", "cmp")
        base = df[df["Model"] == "Majority baseline"]
        if len(base):
            st.caption(f"For scale: always guessing the majority class scores a weighted F1 of "
                       f"{base.iloc[0]['Test weighted F1']:.3f}. Every model beats that baseline and Naive Bayes.")
    with t2:
        fig = go.Figure()
        fig.add_bar(name="False positives (safe flagged as phishing)", x=models["Model"],
                    y=models["False positives"], marker_color="#6B7A99", text=models["False positives"],
                    textposition="outside")
        fig.add_bar(name="False negatives (phishing missed)", x=models["Model"], y=models["False negatives"],
                    marker_color=ACCENT, text=models["False negatives"], textposition="outside")
        fig.update_layout(barmode="group", title=dict(text="Mistakes on the test set (lower is better)",
                                                      font=dict(size=15)))
        st.plotly_chart(style_fig(fig, 400), key="errs")
        st.caption("A missed phishing email is the costly mistake, so false negatives matter most here.")
    with t3:
        fig = go.Figure()
        for c, colr in zip(["Train weighted F1", "CV weighted F1", "Test weighted F1"], ["#6B7A99", INK, ACCENT]):
            fig.add_bar(name=c, x=models["Model"], y=models[c], marker_color=colr,
                        text=models[c].map(lambda v: f"{v:.3f}"), textposition="outside",
                        textfont=dict(size=10), cliponaxis=False)
        fig.update_layout(barmode="group", yaxis=dict(range=[0.95, 1.01]),
                          title=dict(text="Train vs cross-validation vs test (axis starts at 0.95)",
                                     font=dict(size=15)))
        st.plotly_chart(style_fig(fig, 400), key="overfit")
        st.caption("Training scores close to 1.0 with slightly lower CV and test scores are normal for TF-IDF "
                   "models. Random Forest shows the largest gap.")
    with t4:
        a, b = st.columns(2, gap="large")
        for col, name, cap in ((a, "confusion_matrices.png", "Confusion matrices (test set)"),
                               (b, "roc_curves.png", "ROC curves (test set)")):
            with col:
                if (FIG / name).exists():
                    st.image(str(FIG / name), caption=cap)
                else:
                    st.info(f"{name} not found in results/figures.")

    st.markdown("### Full results table")
    st.dataframe(df.round(4), hide_index=True)
    footer()


# =============================================================== PAGE: Explainability
def page_explain():
    page_head("Explainability", "What the model learned, and why it makes individual decisions. Three views: "
              "word weights, SHAP and LIME.")
    t1, t2, t3 = st.tabs(["Top words", "SHAP", "LIME examples"])
    with t1:
        tw = load_csv("top_words_logreg.csv")
        if tw is None:
            st.info("top_words_logreg.csv not found.")
        else:
            a, b = st.columns(2, gap="large")
            ph, sf = tw[tw["class"] == "Phishing"], tw[tw["class"] == "Safe"]
            with a:
                st.plotly_chart(bar_h(ph["word_or_phrase"], ph["LR_coefficient"], ACCENT,
                                      "Top 10 words pushing towards phishing", "Logistic Regression coefficient"),
                                key="tw_ph")
            with b:
                st.plotly_chart(bar_h(sf["word_or_phrase"], sf["LR_coefficient"].abs(), SAFE,
                                      "Top 10 words pushing towards safe", "Coefficient size"), key="tw_sf")
            cue = tw[tw["deceptive_cue"].fillna("") != ""][["class", "word_or_phrase", "deceptive_cue"]]
            if len(cue):
                st.markdown("### Words linked to deceptive cues")
                st.dataframe(cue.rename(columns={"class": "Class", "word_or_phrase": "Word or phrase",
                                                 "deceptive_cue": "Cue type"}), hide_index=True)
            st.info("Look closely at the safe side: some top words (company names, academic terms) describe "
                    "where the training emails came from, not how safe emails read in general. See the "
                    "limitations on the Data and method page.")
    with t2:
        st.markdown("SHAP measures how much each word moves the model's output, averaged over a sample of test emails.")
        c1, c2 = st.columns([1.4, 1], gap="large")
        with c1:
            if (FIG / "shap_summary_logreg.png").exists():
                st.image(str(FIG / "shap_summary_logreg.png"), caption="SHAP summary (Logistic Regression)")
            else:
                st.info("SHAP figure not found. The SHAP step may have been skipped during training.")
        with c2:
            sh = load_csv("top_words_shap.csv")
            if sh is not None:
                st.markdown("**Top 10 by mean |SHAP|**")
                st.dataframe(sh.rename(columns={"word_or_phrase": "Word", "mean_abs_SHAP": "Mean |SHAP|",
                                                "deceptive_cue": "Cue"}), hide_index=True)
    with t3:
        st.markdown("LIME explanations for six real test emails (three phishing, three safe), made with the final model.")
        files = sorted(RES.glob("lime_*_*.html"))
        if not files:
            st.info("No LIME files found in results/.")
        else:
            pick = st.selectbox("Choose an example", [f.stem.replace("lime_", "").replace("_", " #") for f in files])
            f = RES / f"lime_{pick.replace(' #', '_')}.html"
            show_html_file(f, 520)
    footer()


# =============================================================== PAGE: Data and method
def page_method():
    page_head("Data and method", "Where the data comes from, how it was cleaned, and what this system can and "
              "cannot do.")
    t1, t2, t3 = st.tabs(["Dataset", "Pipeline", "Limitations and ethics"])
    with t1:
        st.markdown("Source: the public Kaggle *Phishing Emails* dataset (about 18,650 labelled emails with an "
                    "email text and a Safe/Phishing label).")
        a, b = st.columns([1.3, 1], gap="large")
        with a:
            labels, vals = zip(*CLEANING_FUNNEL)
            fig = go.Figure(go.Funnel(y=list(labels), x=list(vals), marker=dict(color=[INK, "#2B3A63", "#4B5B84", ACCENT]),
                                      textinfo="value"))
            fig.update_layout(title=dict(text="Cleaning funnel", font=dict(size=15)))
            st.plotly_chart(style_fig(fig, 330, legend=False), key="funnel")
        with b:
            fig = go.Figure(go.Pie(labels=list(CLASS_COUNTS), values=list(CLASS_COUNTS.values()), hole=0.6,
                                   marker=dict(colors=[SAFE, ACCENT]), textinfo="label+percent", sort=False))
            fig.update_layout(title=dict(text="Class balance after cleaning", font=dict(size=15)))
            st.plotly_chart(style_fig(fig, 330, legend=False), key="classes")
        st.caption("Removing duplicates before splitting stops identical emails leaking into the test set.")
        for name, cap in (("eda_class_and_length.png", "Class balance and email length"),
                          ("eda_cue_words.png", "Share of emails containing cue words, by class")):
            if (FIG / name).exists():
                st.image(str(FIG / name), caption=cap)
    with t2:
        steps = [
            ("Clean", "Lowercase, strip HTML, mask URLs, email addresses and exclamation marks, keep letters, lemmatize (NLTK)."),
            ("Deduplicate", "Drop empty, very short, conflicting-label and duplicate emails before any split."),
            ("Split", "Stratified 80/20 train/test split. The test set is not used to choose the model."),
            ("Features", "TF-IDF with unigrams and bigrams (30,000 features, minimum document frequency 2)."),
            ("Train and tune", "Naive Bayes, Logistic Regression, Linear SVM and Random Forest with GridSearchCV and 5-fold stratified CV, scored on weighted F1. Class weights handle the imbalance."),
            ("Select", "Pick the model with the best cross-validation score, then compare all models once on the test set."),
            ("Explain", "Logistic Regression coefficients, SHAP for global importance, LIME for single emails."),
            ("Deploy", "Save the model with Joblib and serve it through this Streamlit dashboard."),
        ]
        for i, (t, d) in enumerate(steps, 1):
            st.markdown(f'<div class="card" style="margin-bottom:.6rem"><div class="step-no">STEP {i:02d}</div>'
                        f'<h4>{t}</h4><p>{d}</p></div>', unsafe_allow_html=True)
    with t3:
        st.markdown("### Limitations")
        st.markdown(
            "- **Dataset style.** The model's strongest 'safe' words include things like company and "
            "academic terms. Much of the safe mail in this dataset comes from a few sources, so the model "
            "partly learns where an email came from. Modern, well-written phishing may be scored lower than it deserves.\n"
            "- **Text only.** Links, attachments, headers and sender reputation are not analysed.\n"
            "- **English only,** and one dataset. We tested on held-out data from the same dataset, not on a fresh collection.\n"
            "- **Writing style bias.** Legitimate emails written in an unusual style, or by non-native writers, "
            "may be flagged more often.")
        st.markdown("### Ethics and responsible use")
        st.markdown(
            "- Pasted text is processed for the current prediction only and is not stored.\n"
            "- The output is **decision support**: a risk indicator with an explanation, not a final verdict.\n"
            "- Built for defence and education. It is not a complete security solution, and explanations "
            "could in theory help attackers.")
    footer()


# =============================================================== navigation
PAGE_HOME = st.Page(page_home, title="Home", icon=":material/home:", url_path="home", default=True)
PAGE_ANALYZE = st.Page(page_analyze, title="Analyze email", icon=":material/search:", url_path="analyze")
PAGE_PERF = st.Page(page_perf, title="Model performance", icon=":material/monitoring:", url_path="performance")
PAGE_EXPLAIN = st.Page(page_explain, title="Explainability", icon=":material/lightbulb:", url_path="explainability")
PAGE_METHOD = st.Page(page_method, title="Data and method", icon=":material/science:", url_path="method")

inject_css()
_pages = [PAGE_HOME, PAGE_ANALYZE, PAGE_PERF, PAGE_EXPLAIN, PAGE_METHOD]
try:
    nav = st.navigation(_pages, position="top")
except TypeError:  # older Streamlit: sidebar navigation
    nav = st.navigation(_pages)
nav.run()
