import tensorflow as tf
from tensorflow.keras.applications import EfficientNetV2B0

from config import (
    IMAGE_HEIGHT,
    IMAGE_WIDTH,
    BACKBONE_TRAINABLE
)


def build_backbone():

    input_shape = (
        IMAGE_HEIGHT,
        IMAGE_WIDTH,
        3
    )

    base_model = EfficientNetV2B0(

        include_top=False,

        weights="imagenet",

        input_shape=input_shape

    )

    base_model.trainable = BACKBONE_TRAINABLE

    return base_model