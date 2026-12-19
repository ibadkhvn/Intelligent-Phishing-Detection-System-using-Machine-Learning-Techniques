"""
text_utils.py
Shared text cleaning + deceptive-cue lexicon.
Used by train_pipeline.py (training, LIME) and by the Streamlit app (inference),
so the SAME cleaning is applied everywhere.
"""
import html
import re
from functools import lru_cache

URL_RE = re.compile(r"(https?://\S+|www\.\S+)", re.I)
EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
HTML_TAG_RE = re.compile(r"<[^>]+>")
NON_ALPHA_RE = re.compile(r"[^a-z\s]")
SPACE_RE = re.compile(r"\s+")

# ---------------------------------------------------------------- lemmatizer
_LEMMATIZER = None


def _init_lemmatizer():
    """Try to load the NLTK WordNet lemmatizer. Fall back to no lemmatizing."""
    global _LEMMATIZER
    try:
        from nltk.stem import WordNetLemmatizer
        lem = WordNetLemmatizer()
        try:
            lem.lemmatize("tests")
        except LookupError:
            import nltk
            nltk.download("wordnet", quiet=True)
            nltk.download("omw-1.4", quiet=True)
            lem.lemmatize("tests")
        _LEMMATIZER = lem
    except Exception:
        _LEMMATIZER = False  # lemmatizing unavailable, continue without it


@lru_cache(maxsize=200_000)
def _lemma(word: str) -> str:
    if _LEMMATIZER is None:
        _init_lemmatizer()
    if not _LEMMATIZER:
        return word
    return _LEMMATIZER.lemmatize(word)


# ------------------------------------------------------------------ cleaning
def clean_text(text: str, lemmatize: bool = True) -> str:
    """Lowercase, strip HTML, mask URLs/emails, keep letters only, lemmatize.

    URLs, e-mail addresses and exclamation marks are replaced by placeholder
    tokens (urltoken / emailtoken / exclaimtoken) so TF-IDF can still use the
    fact that they were present.
    """
    text = html.unescape(str(text))
    text = URL_RE.sub(" urltoken ", text)
    text = EMAIL_RE.sub(" emailtoken ", text)
    text = HTML_TAG_RE.sub(" ", text)
    text = text.replace("!", " exclaimtoken ")
    text = text.lower()
    text = NON_ALPHA_RE.sub(" ", text)
    text = SPACE_RE.sub(" ", text).strip()
    if lemmatize:
        text = " ".join(_lemma(w) for w in text.split())
    return text


# ----------------------------------------------------- deceptive-cue lexicon
CUE_LEXICON = {
    "urgency": {
        "urgent", "immediately", "now", "asap", "expire", "expires", "expired",
        "expiry", "limited", "hurry", "deadline", "today", "final", "act",
        "soon", "quickly", "instantly", "within",
    },
    "threat": {
        "suspend", "suspended", "suspension", "terminate", "terminated", "locked",
        "lock", "unauthorized", "illegal", "penalty", "legal", "fraud",
        "warning", "alert", "violation", "closed", "blocked", "compromised",
        "disabled", "restricted",
    },
    "reward": {
        "win", "winner", "won", "prize", "free", "reward", "bonus", "gift",
        "cash", "lottery", "congratulation", "congratulations", "million",
        "claim", "discount", "guaranteed", "offer",
    },
    "credential": {
        "password", "login", "verify", "verification", "confirm", "username",
        "bank", "ssn", "security", "secure", "credit", "card", "pin",
        "identity", "billing", "payment", "account", "update",
    },
    "link/format": {"urltoken", "emailtoken", "exclaimtoken", "click"},
}


def categorize_term(term: str) -> str:
    """Return the deceptive-cue categories a word or bigram touches ('' if none)."""
    words = set(str(term).split())
    cats = [cat for cat, vocab in CUE_LEXICON.items() if words & vocab]
    return ", ".join(cats)
