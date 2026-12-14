"""Encodeur Transformer compact avec masque de séquence explicite."""
import keras
from keras import layers, ops

from src.architectures import EMBED, UNITS
from src.attention import MaskedMean

HEADS = 4
FF_WIDTH = 64


@keras.saving.register_keras_serializable(package="PhishLab")
class LearnedPositions(layers.Layer):
    def build(self, input_shape):
        self.positions = self.add_weight(name="positions", shape=tuple(input_shape[1:]),
                                         initializer="random_uniform", trainable=True)
        super().build(input_shape)

    def call(self, states):
        return states + self.positions


def transformer_model(vocab_size, length, seed):
    keras.backend.clear_session()
    keras.utils.set_random_seed(seed)
    tokens = keras.Input((length,), dtype="int32", name="tokens")
    valid = ops.not_equal(tokens, 0)
    mask = ops.logical_and(ops.expand_dims(valid, 1), ops.expand_dims(valid, 2))
    states = layers.Embedding(vocab_size, EMBED,
                              embeddings_initializer=keras.initializers.RandomUniform(seed=seed),
                              name="embedding")(tokens)
    states = LearnedPositions(name="position")(states)
    context, _ = layers.MultiHeadAttention(
        num_heads=HEADS, key_dim=EMBED // HEADS, dropout=.1, name="self_attention",
    )(states, states, attention_mask=mask, return_attention_scores=True)
    states = layers.LayerNormalization(name="norm_attention")(states + context)
    forward = layers.Dense(FF_WIDTH, activation="relu", name="feed_forward_in")(states)
    forward = layers.Dense(EMBED, name="feed_forward_out")(forward)
    states = layers.LayerNormalization(name="norm_forward")(states + forward)
    pooled = MaskedMean(name="mean")([states, valid])
    hidden = layers.Dense(UNITS, activation="relu", name="classifier_dense",
                          kernel_initializer=keras.initializers.GlorotUniform(seed=seed + 1))(pooled)
    hidden = layers.Dropout(.2, seed=seed + 2)(hidden)
    score = layers.Dense(1, activation="sigmoid", name="score",
                         kernel_initializer=keras.initializers.GlorotUniform(seed=seed + 3))(hidden)
    model = keras.Model(tokens, score, name="transformer")
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=.003), loss="binary_crossentropy",
                  metrics=["accuracy"])
    return model


def self_attention_probe(model):
    return keras.Model(model.input, model.get_layer("self_attention").output[1])
