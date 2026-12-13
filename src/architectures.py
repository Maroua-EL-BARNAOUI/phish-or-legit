"""Comparaisons appariées et baselines de l'atelier."""
import keras
from keras import layers, ops
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from src.attention import AdditiveAttention, MaskedMean
from src.preprocess import normalize, tokenize

EMBED = 32
UNITS = 32


def classical_model(key, seed):
    if key == "majority":
        return DummyClassifier(strategy="most_frequent")
    options = dict(preprocessor=normalize, ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    if key == "lr_char":
        options.update(analyzer="char_wb", ngram_range=(2, 5), min_df=3)
    estimator = (MultinomialNB(alpha=.1) if key.startswith("nb")
                 else LogisticRegression(max_iter=1000, C=3, random_state=seed))
    pipe = Pipeline([("tfidf", TfidfVectorizer(**options)), ("clf", estimator)])
    # Each calibration fold fits its own TF-IDF.
    return CalibratedClassifierCV(pipe, method="sigmoid", cv=5) if key.endswith("_cal") else pipe


def neural_model(key, vocab_size, length, seed):
    keras.backend.clear_session()
    keras.utils.set_random_seed(seed)
    inputs = keras.Input((length,), dtype="int32", name="tokens")
    valid = ops.not_equal(inputs, 0)
    x = layers.Embedding(vocab_size, EMBED,
                         embeddings_initializer=keras.initializers.RandomUniform(seed=seed),
                         name="embedding")(inputs)
    recurrent = key.startswith(("rnn", "bilstm"))
    attends = key.endswith(("_att", "_weight"))
    if recurrent:
        if key.startswith("rnn"):
            x = layers.SimpleRNN(UNITS, return_sequences=attends, name="encoder")(x, mask=valid)
        else:
            x = layers.Bidirectional(layers.LSTM(UNITS // 2, return_sequences=attends),
                                     name="encoder")(x, mask=valid)
    else:
        x = layers.Dense(UNITS, activation="relu", name="token_dense")(x)
    if attends:
        x, _ = AdditiveAttention(name="attention")([x, valid])
    elif not recurrent:
        x = MaskedMean(name="mean")([x, valid])
    x = layers.Dense(UNITS, activation="relu", name="classifier_dense",
                     kernel_initializer=keras.initializers.GlorotUniform(seed=seed + 1))(x)
    x = layers.Dropout(.2, seed=seed + 2)(x)
    scores = layers.Dense(1, activation="sigmoid", name="score",
                          kernel_initializer=keras.initializers.GlorotUniform(seed=seed + 3))(x)
    model = keras.Model(inputs, scores, name=key)
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=.003),
                  loss="binary_crossentropy", metrics=["accuracy"])
    return model


def attention_probe(model):
    return keras.Model(model.input, model.get_layer("attention").output[1])
