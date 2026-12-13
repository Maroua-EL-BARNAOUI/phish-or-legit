"""Normalisation du guide et encodage séquentiel appris sur le train."""
from collections import Counter
from pathlib import Path
import json
import re
import unicodedata

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"
MODELS = ROOT / "models"
URL = re.compile(r"(?:https?://|www\.)\S+|\b\w+\.(?:com|org|info|ly)\S*", re.I)
MONEY = re.compile(r"\$\s?\d+(?:[.,]\d+)?")
NUMBER = re.compile(r"\d+")
WORD = re.compile(r"[^\W_]+(?:'[^\W_]+)*", re.UNICODE)
OPENER = re.compile(r"^(?:dear customer|alert|notice|hello|hi|hey|reminder|fyi)\s*[:,]\s*")
SLOTS = re.compile(
    r"\b(?:northbank|delta credit|atlas pay|civic savings|swiftpost|parcelgo|bluefreight|"
    r"streambox|clouddrive|musicnest|dinner|lunch|coffee|the match|noon|"
    r"tomorrow at numtok|friday at numtok|numtok(?:am|pm)|numtok:numtok)\b"
)

def normalize(text):
    text = unicodedata.normalize("NFKC", text).casefold().replace("’", "'")
    return NUMBER.sub(" numtok ", MONEY.sub(" moneytok ", URL.sub(" urltok ", text)))


def tokenize(text):
    return WORD.findall(normalize(text))


def canonical(text):
    return " ".join(tokenize(text))


def template_key(text):
    # The generator stores no template IDs. Approximate its first topical fragment.
    text = OPENER.sub("", " ".join(normalize(text).split()))
    text = SLOTS.sub(" slottok ", text)
    sentence = re.split(r"[.!?]", text, maxsplit=1)[0]
    return " ".join(WORD.findall(sentence))


def load_data(path=DATA / "messages.csv"):
    data = pd.read_csv(path, keep_default_na=False)
    if not data.label.isin(["legit", "phish"]).all() or not data.text.str.strip().ne("").all():
        raise ValueError("Classes ou messages invalides dans le CSV.")
    return data.assign(y=data.label.map({"legit": 0, "phish": 1}),
                       canonical=data.text.map(canonical), template=data.text.map(template_key))


def partitions(data, protocol, seed=42):
    groups = data.canonical if protocol == "principal" else data.template
    # Keep canonical equivalents in one group even if punctuation changes the template proxy.
    if protocol != "principal":
        parent = {key: key for key in groups.unique()}

        def representative(key):
            while parent[key] != key:
                key = parent[key]
            return key

        for _, keys in data.groupby("canonical").template:
            first = representative(keys.iloc[0])
            for key in keys.unique():
                parent[representative(key)] = first
        groups = groups.map(representative)

    # Some large template groups are uneven. Choose the 60/20/20 partition
    # closest to target counts for both classes among deterministic candidates.
    y = data.y.to_numpy()
    target = np.array([0.6, 0.2, 0.2])[:, None] * np.bincount(y)
    winner = None
    for offset in range(12 if protocol == "templates" else 4):
        folds = [test for _, test in StratifiedGroupKFold(
            n_splits=5, shuffle=True, random_state=seed + offset).split(data, y, groups)]
        for val in range(5):
            for test in range(5):
                if val == test:
                    continue
                train = np.sort(np.concatenate([f for i, f in enumerate(folds) if i not in (val, test)]))
                indexes = train, np.sort(folds[val]), np.sort(folds[test])
                counts = np.array([np.bincount(y[i], minlength=2) for i in indexes])
                error = np.square((counts - target) / target).sum()
                if counts.min() and (winner is None or error < winner[0]):
                    winner = error, indexes
    if winner is None:
        raise ValueError("Partition stratifiée impossible.")
    indexes = dict(zip(("train", "val", "test"), winner[1]))
    sets = [set(groups.iloc[i]) for i in indexes.values()]
    assert not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])
    return indexes, groups


class Encoder:
    """0 = PAD, 1 = token inconnu, 2+ = vocabulaire appris."""
    def __init__(self, vocabulary, length):
        self.vocabulary = vocabulary
        self.length = length
        self.ids = {word: i for i, word in enumerate(vocabulary, start=2)}

    @classmethod
    def fit(cls, texts, max_vocab=2000):
        documents = [tokenize(t) for t in texts]
        counts = Counter(token for doc in documents for token in doc)
        words = sorted(counts, key=lambda token: (-counts[token], token))
        length = int(np.clip(np.quantile([len(d) for d in documents], .995, method="higher"), 8, 64))
        return cls([word for word in words if counts[word] >= 2][:max_vocab - 2], length)

    def encode(self, texts):
        x = np.zeros((len(texts), self.length), dtype=np.int32)
        for i, text in enumerate(texts):
            words = tokenize(text)[:self.length]
            x[i, :len(words)] = [self.ids.get(word, 1) for word in words]
        return x

    def save(self, path):
        path.write_text(json.dumps({"vocabulary": self.vocabulary, "length": self.length},
                                   ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path):
        return cls(**json.loads(path.read_text(encoding="utf-8")))


def demo_text(text):
    """Afficher les mêmes caractéristiques lexicales, avec un lien inerte."""
    return URL.sub("https://message.invalid/lien", text)
