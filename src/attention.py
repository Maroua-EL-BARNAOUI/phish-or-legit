"""Agrégation masquée et attention additive réutilisable."""
import keras
from keras import layers, ops


@keras.saving.register_keras_serializable(package="PhishLab")
class MaskedMean(layers.Layer):
    def call(self, inputs):
        states, valid = inputs
        valid = ops.cast(ops.expand_dims(valid, -1), states.dtype)
        return ops.sum(states * valid, axis=1) / ops.maximum(ops.sum(valid, axis=1), 1.0)


@keras.saving.register_keras_serializable(package="PhishLab")
class AdditiveAttention(layers.Layer):
    def __init__(self, units=24, **kwargs):
        super().__init__(**kwargs)
        self.supports_masking = True
        self.units = units
        self.projection = layers.Dense(units, activation="tanh", name="projection")
        self.scorer = layers.Dense(1, use_bias=False, name="score")

    def build(self, input_shape):
        states_shape, _ = input_shape
        self.projection.build(states_shape)
        self.scorer.build((*states_shape[:-1], self.units))
        super().build(input_shape)

    def call(self, inputs):
        states, valid = inputs
        scores = ops.squeeze(self.scorer(self.projection(states)), axis=-1)
        # Mask before softmax. The finite sentinel also handles all-PAD rows.
        scores = ops.where(valid, scores, ops.cast(-1e4, scores.dtype))
        weights = ops.softmax(scores, axis=1)
        weights = ops.where(valid, weights, ops.zeros_like(weights))
        mass = ops.sum(weights, axis=1, keepdims=True)
        weights = weights / ops.where(mass > 0, mass, ops.ones_like(mass))
        context = ops.sum(states * ops.expand_dims(weights, -1), axis=1)
        return context, weights

    def get_config(self):
        return {**super().get_config(), "units": self.units}

    def compute_mask(self, inputs, previous_mask):
        # The context has no time axis. The returned weights already encode the mask.
        return None, None
