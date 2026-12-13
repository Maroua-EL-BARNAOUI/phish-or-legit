"""Services locaux de lecture des artefacts et d'inférence."""
import json

import joblib
import numpy as np

from src.evaluate import feature_contributions
from src.model_names import ATT_IDS, CLASSICAL
from src.preprocess import Encoder, MODELS, RESULTS, tokenize

ALIASES = {"bilstm_threshold": "bilstm_att", "bilstm_weight_threshold": "bilstm_weight"}


def load_bundle(key):
    key = ALIASES.get(key, key)
    if key in CLASSICAL:
        return joblib.load(MODELS / f"{key}.joblib"), None, None

    import keras
    from src.architectures import attention_probe

    model = keras.models.load_model(MODELS / f"{key}.keras", compile=False)
    probe = attention_probe(model) if key in ATT_IDS else None
    return model, Encoder.load(MODELS / "encoder.json"), probe


def classify(message, key, bundle):
    words = tokenize(message)
    if not words:
        raise ValueError("Saisis un message contenant au moins un token.")
    key = ALIASES.get(key, key)
    model, encoder, probe = bundle
    output = dict(score=0.0, tokens=[], weights=[], oov=[], truncated=0, contributions=[])
    if encoder is None:
        if key == "majority":
            output["score"] = float(model.classes_[np.argmax(model.class_prior_)])
        else:
            output["score"] = float(model.predict_proba([message])[0, 1])
            if key in ("nb", "lr", "lr_char"):
                output["contributions"] = feature_contributions(model, message)
    else:
        x = encoder.encode([message])
        output["score"] = float(model(x, training=False).numpy()[0, 0])
        output["truncated"] = max(0, len(words) - encoder.length)
        if probe is not None:
            output["tokens"] = words[:encoder.length]
            output["oov"] = [word not in encoder.ids for word in output["tokens"]]
            output["weights"] = probe(x, training=False).numpy()[0, :len(output["tokens"])].tolist()
    return output


def get_examples():
    cases = json.loads((RESULTS / "logistic_cases.json").read_text(encoding="utf-8"))
    captions = {"VP": "Phishing · bien classé", "VN": "Legitimate · bien classé",
                "FP": "Legitimate · fausse alerte", "FN": "Phishing · message manqué"}
    return {captions[k]: cases[k]["text"] for k in captions if k in cases}
