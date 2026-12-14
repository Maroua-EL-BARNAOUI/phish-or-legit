# Phish or Legit

Application Streamlit de démonstration du Lab 04. Elle compare Naive Bayes, régression logistique, MLP, RNN BiLSTM et Transformer Encoder sur des messages synthétiques. Elle compare également les embeddings standards, Word2Vec CBOW et Word2Vec Skip-gram. Les visualisations montrent les contributions ou l’attention selon le modèle choisi. La décision se met à jour lorsque le seuil change.

[Ouvrir l’application publique](https://phish-or-legit-4whbbjhmskxtqo82ppoapn.streamlit.app/).

Les modèles entraînés sont fournis. L’application recharge les modèles en mémoire à la première utilisation. Les exemples de démonstration sont synthétiques et les liens affichés utilisent un domaine réservé.

## Lancement local

```sh
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Utiliser Python 3.13. L’application aide à la décision humaine et ne bloque aucun message.
