CLASSICAL = {
    "majority": "Classe majoritaire",
    "nb": "Naive Bayes",
    "lr": "Régression logistique",
    "nb_cal": "Naive Bayes calibré",
    "lr_cal": "Régression logistique calibrée",
    "lr_char": "Régression logistique caractère",
}
NEURAL = {
    "mlp": "MLP",
    "mlp_att": "MLP + Attention",
    "rnn": "RNN",
    "rnn_att": "RNN + Attention",
    "bilstm": "BiLSTM",
    "bilstm_att": "BiLSTM + Attention",
    "bilstm_weight": "BiLSTM + Attention + Poids",
}
NAMES = {**CLASSICAL, **NEURAL, "bilstm_threshold": "BiLSTM + Attention + Seuil",
         "bilstm_weight_threshold": "BiLSTM + Attention + Poids + Seuil"}
BASE_IDS = ["majority", "nb", "lr", *NEURAL]
ATT_IDS = ["mlp_att", "rnn_att", "bilstm_att", "bilstm_weight"]
EXT_ARCHITECTURES = {k: NEURAL[k] for k in ("mlp", "mlp_att", "rnn", "rnn_att")}
EXT_ARCHITECTURES["transformer"] = "Transformer Encoder"
EMBEDDING_LABELS = {"standard": "Standard", "cbow": "Word2Vec CBOW", "skipgram": "Word2Vec Skip-gram"}


def extension_model_id(architecture, embedding):
    return architecture if embedding == "standard" else f"{architecture}_{embedding}"


def model_architecture(key):
    architecture, _, embedding = key.rpartition("_")
    return architecture if embedding in ("cbow", "skipgram") else key


EXT_NEURAL = {"transformer": EXT_ARCHITECTURES["transformer"]}
EXT_NEURAL.update({
    extension_model_id(arch, representation): f"{name} · {label}"
    for representation, label in EMBEDDING_LABELS.items() if representation != "standard"
    for arch, name in EXT_ARCHITECTURES.items()
})
NAMES.update(EXT_NEURAL)
