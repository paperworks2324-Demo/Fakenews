"""
=========================================================
CBAM Attention Module
MDD-MI-LAPINN
Final Version 2.0
(Keras 3 Compatible)
=========================================================
"""

import tensorflow as tf

from tensorflow.keras.layers import (
    GlobalAveragePooling2D,
    GlobalMaxPooling2D,
    Dense,
    Conv2D,
    Concatenate,
    Multiply,
    Add,
    Activation
)

#########################################################
# CUSTOM LAYERS (Keras 3 Compatible)
#########################################################

@tf.keras.utils.register_keras_serializable()
class ChannelMean(tf.keras.layers.Layer):

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def call(self, inputs):
        return tf.reduce_mean(
            inputs,
            axis=-1,
            keepdims=True
        )

    def get_config(self):
        return super().get_config()


@tf.keras.utils.register_keras_serializable()
class ChannelMax(tf.keras.layers.Layer):

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def call(self, inputs):
        return tf.reduce_max(
            inputs,
            axis=-1,
            keepdims=True
        )

    def get_config(self):
        return super().get_config()


#########################################################
# CHANNEL ATTENTION
#########################################################

def channel_attention(inputs, ratio=8):

    channels = int(inputs.shape[-1])

    avg_pool = GlobalAveragePooling2D(
        keepdims=True
    )(inputs)

    max_pool = GlobalMaxPooling2D(
        keepdims=True
    )(inputs)

    shared_dense1 = Dense(
        channels // ratio,
        activation="relu",
        kernel_initializer="he_normal",
        use_bias=True
    )

    shared_dense2 = Dense(
        channels,
        kernel_initializer="he_normal",
        use_bias=True
    )

    avg_out = shared_dense2(
        shared_dense1(avg_pool)
    )

    max_out = shared_dense2(
        shared_dense1(max_pool)
    )

    attention = Activation("sigmoid")(

        Add()([avg_out, max_out])

    )

    return Multiply()([inputs, attention])


#########################################################
# SPATIAL ATTENTION
#########################################################

def spatial_attention(inputs):

    avg_pool = ChannelMean()(inputs)

    max_pool = ChannelMax()(inputs)

    concat = Concatenate(axis=-1)(

        [avg_pool, max_pool]

    )

    attention = Conv2D(

        filters=1,

        kernel_size=7,

        strides=1,

        padding="same",

        activation="sigmoid",

        kernel_initializer="he_normal",

        use_bias=False

    )(concat)

    return Multiply()([inputs, attention])


#########################################################
# COMPLETE CBAM
#########################################################

def cbam_block(inputs):

    x = channel_attention(inputs)

    x = spatial_attention(x)

    return x


#########################################################
# TEST
#########################################################

if __name__ == "__main__":

    sample = tf.random.normal(

        (1, 224, 224, 64)

    )

    output = cbam_block(sample)

    print()

    print("Input Shape :", sample.shape)

    print("Output Shape:", output.shape)