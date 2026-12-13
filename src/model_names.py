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
