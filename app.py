"""Interface locale de classification, d'interprétation et de résultats."""
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parent / "results" / ".mpl"))
import altair as alt
import pandas as pd
import streamlit as st

from src.inference import ALIASES, classify, get_examples, load_bundle
from src.model_names import ATT_IDS, EMBEDDING_LABELS, EXT_NEURAL, NAMES, model_architecture
from src.preprocess import MODELS, RESULTS

st.set_page_config(page_title="Phish or Legit", page_icon=":material/fact_check:", layout="wide")
FIG = RESULTS / "figures"
FEATURE_MODELS = ("lr", "nb", "lr_char")


@st.cache_resource
def get_model(key):
    return load_bundle(key)


@st.cache_data
def load_results(filename):
    return pd.read_csv(RESULTS / filename)


@st.cache_data
def examples_data():
    return get_examples()


def canonical_key(key):
    return ALIASES.get(key, key)


def label(score, threshold):
    return "Phishing" if score >= threshold else "Legitimate"


def selected_threshold():
    if st.session_state.model not in ALIASES:
        return .5
    data = load_results("tableau_global.csv")
    return float(data.loc[data.model.eq(st.session_state.model), "threshold"].iloc[0])


def update_threshold():
    st.session_state.threshold = round(selected_threshold(), 6)


def use_example():
    st.session_state.message = examples_data()[st.session_state.example]
    st.session_state.analyzed = ""


def predict(key, message):
    key = canonical_key(key)
    return classify(message, key, get_model(key))


def attention_chart(results):
    records = []
    for key, output in results.items():
        for pos, (token, weight, oov) in enumerate(zip(output["tokens"], output["weights"], output["oov"]), 1):
            records.append({"Position": pos, "Token": token, "α": weight, "Modèle": NAMES[key],
                            "Hors vocabulaire": "Oui" if oov else "Non", "Étiquette": f"{pos} · {token}"})
    data = pd.DataFrame(records)
    heatmap = alt.Chart(data).mark_rect(cornerRadius=2, stroke="white").encode(
        x=alt.X("Étiquette:N", sort=alt.SortField("Position"), title="Position et token normalisé",
                axis=alt.Axis(labelAngle=-55, labelLimit=115)),
        y=alt.Y("Modèle:N", sort=[NAMES[k] for k in results], title=None,
                axis=alt.Axis(labelLimit=240, labelOverlap=False)),
        color=alt.Color("α:Q", scale=alt.Scale(scheme="tealblues"), title="Poids α"),
        tooltip=["Modèle", "Position", "Token", "Hors vocabulaire", alt.Tooltip("α:Q", format=".4f")],
    )
    st.altair_chart(heatmap, width="stretch", height=172 + len(results) * 23,
                    alt="Poids d’attention par token et par modèle")
    st.caption("Chaque ligne totalise 1 sur les tokens affichés. Un poids d’attention mesure la pondération interne. "
               "Il ne démontre pas l’effet causal du token sur le score.")
    if any(output["truncated"] for output in results.values()):
        st.caption("La carte porte sur le préfixe conservé après troncature.")


def self_attention_chart(output, key):
    layers = output["self_attention"]
    head = st.selectbox("Tête d’auto-attention", list(range(1, len(layers) + 1)), key=f"head_{key}")
    tokens = [f"{i} · {token}" for i, token in enumerate(output["tokens"], 1)]
    records = [
        {"Requête": query, "Clé": reference, "Poids": weight}
        for query, weights in zip(tokens, layers[head - 1])
        for reference, weight in zip(tokens, weights)
    ]
    heatmap = alt.Chart(pd.DataFrame(records)).mark_rect().encode(
        x=alt.X("Clé:N", sort=tokens, title="Token lu (clé)", axis=alt.Axis(labelAngle=-55)),
        y=alt.Y("Requête:N", sort=tokens, title="Token qui lit (requête)",
                axis=alt.Axis(labelOverlap=False, labelLimit=136)),
        color=alt.Color("Poids:Q", scale=alt.Scale(scheme="tealblues")),
        tooltip=["Requête", "Clé", alt.Tooltip("Poids:Q", format=".4f")],
    )
    st.altair_chart(heatmap, width="stretch", height=max(225, 16 * len(tokens) + 96),
                    alt="Matrice des poids entre tokens pour une tête du Transformer")
    st.caption("Chaque ligne représente la distribution lue par un token dans cette tête. "
               "Les poids indiquent des interactions internes entre positions.")


def show_contributions(output, key):
    contrib = output["contributions"]
    st.subheader("Contributions au log-odds")
    positive, negative = st.columns(2)
    for col, title, direction in ((positive, "Vers Phishing", 1), (negative, "Vers Legitimate", -1)):
        col.markdown("**" + title + "**")
        ranked = [(feature, value) for feature, value in contrib if value * direction > 0][:6]
        if ranked:
            table = pd.DataFrame(ranked, columns=["Caractéristique", "Contribution"])
            col.dataframe(table, hide_index=True, alt=title,
                          column_config={"Contribution": st.column_config.NumberColumn(format="%.3f")})
        else:
            col.caption("Aucune caractéristique active de ce signe.")
    st.caption("Contribution = TF-IDF × coefficient." if key != "nb" else
               "Contribution = TF-IDF × différence des log-vraisemblances entre les deux classes.")


def analyze_page():
    if not (MODELS / "encoder.json").is_file() or not (RESULTS / "logistic_cases.json").is_file():
        st.error("Les artefacts sont nécessaires. Exécute python -m src.train et python -m src.visualize.")
        return
    examples = examples_data()
    for key, value in {"example": next(iter(examples)), "model": "lr", "analyzed": "",
                       "message": next(iter(examples.values())), "threshold": .5}.items():
        st.session_state.setdefault(key, value)

    inputs, result = st.columns([1.15, 1], gap="large", vertical_alignment="top")
    with inputs:
        st.subheader("Message")
        st.selectbox("Exemple synthétique", list(examples), key="example", on_change=use_example)
        st.text_area("Texte à analyser", key="message", height=138, max_chars=5000)
        st.button("Classifier", key="run", type="primary",
                  on_click=lambda: st.session_state.update(analyzed=st.session_state.message.strip()))
    with result:
        st.subheader("Décision")
        available = [k for k in NAMES if k not in EXT_NEURAL or (MODELS / f"{k}.keras").is_file()]
        st.selectbox("Modèle", available, format_func=NAMES.get, key="model", on_change=update_threshold)
        threshold = st.slider("Seuil de décision", 0.0, 1.0, step=.000001, format="%.3f", key="threshold")
        st.caption("Le seuil s’applique immédiatement au message classifié.")
        message = st.session_state.analyzed
        if not message:
            st.info("Choisis un exemple ou saisis un message, puis sélectionne Classifier.")
            return
        key = st.session_state.model
        try:
            output = predict(key, message)
        except ValueError as error:
            st.error(str(error))
            return
        decision = label(output["score"], threshold)
        with st.container(border=True, horizontal=True):
            st.metric("Classe prédite", decision)
            st.metric("Score Phishing", f"{output['score']:.3f}")
        st.caption("Le score dépend du modèle et sa calibration peut varier.")
        if message != st.session_state.message.strip():
            st.caption("Résultat du dernier message classifié.")
        if key == "lr":
            calibration = predict("lr_cal", message)["score"]
            st.caption(f"Score de la variante logistique calibrée sur l’entraînement · {calibration:.3f}")

    base = canonical_key(key)
    if base in FEATURE_MODELS:
        show_contributions(output, base)
    elif model_architecture(base) in ATT_IDS:
        st.subheader("Attention sur les tokens")
        attention_chart({base: output})
    elif output["self_attention"]:
        st.subheader("Auto-attention du Transformer")
        self_attention_chart(output, base)
    st.divider()
    if st.toggle("Comparer des modèles au seuil courant", key="compare"):
        groups = {"Modèles de l’atelier": [k for k in NAMES if k not in ALIASES and k not in EXT_NEURAL]}
        for representation, description in EMBEDDING_LABELS.items():
            if representation != "standard":
                keys = [k for k in available if k.endswith("_" + representation)]
                if keys:
                    groups[description] = keys
        transformers = [k for k in available if model_architecture(k) == "transformer"]
        if transformers:
            groups["Transformer · trois embeddings"] = transformers
        group = st.selectbox("Modèles à comparer", list(groups), key="comparison_group")
        scores = {k: output if k == base else predict(k, message) for k in groups[group]}
        rows = [{"Modèle": NAMES[k], "Score Phishing": v["score"], "Décision": label(v["score"], threshold)}
                for k, v in scores.items()]
        st.dataframe(pd.DataFrame(rows), hide_index=True, alt="Scores et décisions par modèle",
                     column_config={"Score Phishing": st.column_config.NumberColumn(format="%.3f")})
        additive = {k: value for k, value in scores.items() if value["weights"]}
        if additive:
            st.subheader("Attention comparée")
            attention_chart(additive)


def results_page():
    st.subheader("Résultats expérimentaux")
    protocol = st.segmented_control("Découpage", ["principal", "templates"], default="principal",
                                    format_func=lambda x: {"principal": "Principal", "templates": "Par templates"}[x],
                                    key="protocol")
    protocol = protocol or "principal"
    path = f"metrics_{protocol}.csv"
    if not (RESULTS / path).is_file():
        st.info("Les résultats apparaissent une fois les expériences exécutées.")
        return
    data = load_results(path)
    seed = st.selectbox("Graine d’initialisation", list(data.seed.unique()), key="result_seed")
    first = data[data.seed.eq(seed)].copy()
    if seed != data.seed.iloc[0]:
        first = pd.concat([data[data.seed.eq(data.seed.iloc[0]) & ~data.model.isin(first.model)], first])
    extended_file = f"word2vec_metrics_{protocol}.csv"
    if (RESULTS / extended_file).is_file():
        extra = load_results(extended_file)
        first = pd.concat([first.assign(pretrain_s=0.0), extra[extra.seed.eq(seed)]], ignore_index=True)
    cols = {"name": "Modèle", "threshold": "Seuil", "accuracy": "Exactitude", "precision": "Précision",
            "recall": "Rappel", "f1": "F1", "f2": "F2", "roc_auc": "ROC-AUC", "pr_auc": "PR-AUC",
            "average_precision": "AP", "brier": "Brier", "fpr": "Taux FP", "fnr": "Taux FN",
            "params": "Paramètres", "train_s": "Entraînement (s)", "infer_ms_msg": "Inférence (ms/msg)"}
    if "pretrain_s" in first:
        cols["pretrain_s"] = "Préentraînement commun (s)"
    st.dataframe(first[list(cols)].rename(columns=cols), hide_index=True, alt="Comparatif des mesures sur test",
                 column_config={name: st.column_config.NumberColumn(format="%.3f")
                                for name in cols.values() if name not in ("Modèle", "Paramètres")})
    if seed != data.seed.iloc[0]:
        st.caption("Les baselines classiques sont reprises de la première graine. Leur entraînement est déterministe.")
    choices = {"Précision–rappel": "pr", "ROC": "roc", "Confusions": "confusions", "Calibration": "calibration",
               "Apprentissage · loss": "historique_loss", "Apprentissage · exactitude": "historique_accuracy",
               "Comparatif": "comparatif", "Templates": "templates", "Ablations": "ablations",
               "Seuil sur validation": "seuil_validation", "Comparaison des embeddings": "word2vec_comparatif",
               "Préentraînement Word2Vec": "word2vec_historiques", "Transformer multi-têtes": "transformer_tetes"}
    choices = {label: figure for label, figure in choices.items() if (FIG / f"{figure}.png").is_file()}
    view = st.selectbox("Figure de synthèse", list(choices), key="figure")
    path = FIG / f"{choices[view]}.png"
    if path.is_file():
        st.image(str(path), alt=view, width="stretch")
        if view == "Seuil sur validation":
            st.caption("Courbes calculées sur les 399 messages de validation de la graine 42. Le maximum de F2 fixe le seuil.")
        elif view == "Comparaison des embeddings":
            st.caption("Moyennes sur trois initialisations du test principal.")
        elif view == "Préentraînement Word2Vec":
            st.caption("Pertes auto-supervisées sur le train, moyennées par objectif sur trois graines.")
        elif view == "Transformer multi-têtes":
            st.caption("Quatre cartes issues du même message synthétique de test.")
        else:
            st.caption("Figures à la première graine. Les ablations agrègent les trois graines. "
                       "Les matrices de confusion et les courbes de classement utilisent le test principal.")


def architecture_page():
    st.subheader("Architectures")
    labels = {k: NAMES[k] for k in ("mlp", "mlp_att", "rnn", "rnn_att", "bilstm", "bilstm_att")}
    if (FIG / "architecture_transformer.png").is_file():
        labels["transformer"] = NAMES["transformer"]
    selection = st.selectbox("Architecture neuronale", list(labels), format_func=labels.get, key="architecture")
    path = FIG / f"architecture_{selection}.png"
    if path.exists():
        st.image(str(path), alt=f"Schéma de {labels[selection]}", width="stretch")
    if selection == "transformer":
        st.latex(r"\mathrm{Attention}(Q,K,V)=\mathrm{softmax}(QK^\top/\sqrt{d_k})V")
        st.markdown("L’encodeur ajoute une position apprise à chaque embedding. Quatre têtes comparent "
                    "les positions valides, puis une moyenne masquée alimente la tête de classification.")
        return
    st.markdown("L’embedding de dimension 32 est appris pendant l’entraînement. Le masque exclut le padding. "
                "Dans les variantes récurrentes avec attention, chaque état caché participe au calcul du contexte.")
    st.latex(r"e_i=v^	op 	anh(W h_i+b),quad alpha_i=mathrm{softmax}_{jinmathcal V}(e_i),quad c=sum_{iinmathcal V}alpha_i h_i")
    st.caption("Dans le MLP, hᵢ est calculé indépendamment pour chaque token. Dans le RNN et le BiLSTM, hᵢ dépend du contexte.")


st.title("Phish or Legit")
st.caption("Cet outil aide à la décision humaine et ne bloque aucun message. Les exemples et les données sont synthétiques.")
section = st.segmented_control("Vue", ["Classification", "Résultats", "Architectures"],
                               default="Classification", label_visibility="collapsed", key="section")
if section == "Résultats":
    results_page()
elif section == "Architectures":
    architecture_page()
else:
    analyze_page()
