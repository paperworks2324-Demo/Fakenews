"""
=========================================================
Physics-Informed Feature Constraint Layer
MDD-MI-LAPINN (Final Version)
=========================================================
"""

import tensorflow as tf

from tensorflow.keras.layers import Layer


@tf.keras.utils.register_keras_serializable()
class PhysicsLayer(Layer):

    def __init__(
        self,
        epsilon=1e-6,
        **kwargs
    ):

        super().__init__(**kwargs)

        self.epsilon = epsilon

    #####################################################

    def call(self, inputs):

        # Feature Mean
        feature_mean = tf.reduce_mean(

            inputs,

            axis=[1, 2],

            keepdims=True

        )

        # Feature Standard Deviation
        feature_std = tf.math.reduce_std(

            inputs,

            axis=[1, 2],

            keepdims=True

        )

        # Physics Normalization
        normalized = (

            inputs - feature_mean

        ) / (

            feature_std + self.epsilon

        )

        # Physics Constraint

        physics_feature = (

            normalized * feature_std

        ) + feature_mean

        return physics_feature

    #####################################################

    def get_config(self):

        config = super().get_config()

        config.update({

            "epsilon": self.epsilon

        })

        return config