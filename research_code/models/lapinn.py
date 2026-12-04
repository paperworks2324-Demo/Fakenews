"""
=========================================================
MDD-MI-LAPINN
Final Architecture
=========================================================
"""

import tensorflow as tf

from tensorflow.keras.layers import (
    Dense,
    Dropout,
    BatchNormalization,
    GlobalAveragePooling2D,
    Concatenate,
    Input
)

from tensorflow.keras.models import Model

from config import (

    INPUT_SHAPE,

    DENSE_1_UNITS,

    DENSE_2_UNITS,

    DROPOUT_1,

    DROPOUT_2,

    BACKBONE_TRAINABLE,

    NUM_CLASSES,

    CLASSIFICATION_ACTIVATION

)

from models.backbone import build_backbone
from models.attention import cbam_block
from models.physics_layer import PhysicsLayer


#############################################################
# Build Model
#############################################################

def build_lapinn():

    #####################################################
    backbone = build_backbone()

    #####################################################

    inputs = backbone.input

    #####################################################

    x = backbone.output

    #####################################################
    # CBAM
    #####################################################

    attention_features = cbam_block(x)

    #####################################################
    # Physics Layer
    #####################################################

    physics_features = PhysicsLayer()(attention_features)

    #####################################################
    # Feature Fusion
    #####################################################

    x = Concatenate(

        axis=-1,

        name="Feature_Fusion"

    )([

        attention_features,

        physics_features

    ])

    #####################################################
    # GAP
    #####################################################

    x = GlobalAveragePooling2D(

        name="GlobalAveragePooling"

    )(x)

    #####################################################

    x = Dense(

        DENSE_1_UNITS,

        activation="relu",

        kernel_initializer="he_normal",

        name="Dense_512"

    )(x)

    x = BatchNormalization()(x)

    x = Dropout(

        DROPOUT_1

    )(x)

    #####################################################

    x = Dense(

        DENSE_2_UNITS,

        activation="relu",

        kernel_initializer="he_normal",

        name="Dense_256"

    )(x)

    x = BatchNormalization()(x)

    x = Dropout(

        DROPOUT_2

    )(x)

    #####################################################

    outputs = Dense(

        NUM_CLASSES,

        activation=CLASSIFICATION_ACTIVATION,

        name="Prediction"

    )(x)

    #####################################################

    model = Model(

        inputs,

        outputs,

        name="MDD_MI_LAPINN"

    )

    return model


#############################################################
# Test
#############################################################

if __name__ == "__main__":

    model = build_lapinn()

    model.summary(
        line_length=120
    )