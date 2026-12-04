"""
=========================================================
Loss Functions
MDD-MI-LAPINN (Final Version)
=========================================================
"""

import tensorflow as tf


############################################################
# Binary Cross Entropy
############################################################

def binary_loss(
    y_true,
    y_pred
):

    return tf.reduce_mean(

        tf.keras.losses.binary_crossentropy(

            y_true,

            y_pred

        )

    )


############################################################
# Physics Consistency Loss
############################################################

def physics_consistency_loss(
    y_pred
):

    prediction_mean = tf.reduce_mean(y_pred)

    prediction_std = tf.math.reduce_std(y_pred)

    return tf.square(prediction_std) + tf.square(
        prediction_mean - 0.5
    )


############################################################
# L2 Weight Regularization
############################################################

def l2_regularization(
    model,
    weight=1e-5
):

    reg_loss = 0.0

    for variable in model.trainable_variables:

        reg_loss += tf.nn.l2_loss(variable)

    return weight * reg_loss


############################################################
# Final Combined Loss
############################################################

class MDDMILAPINNLoss:

    def __init__(

        self,

        alpha=1.0,

        beta=0.05

    ):

        self.alpha = alpha

        self.beta = beta

    def __call__(

        self,

        y_true,

        y_pred

    ):

        bce = binary_loss(

            y_true,

            y_pred

        )

        physics = physics_consistency_loss(

            y_pred

        )

        total = (

            self.alpha * bce

        ) + (

            self.beta * physics

        )

        return total

    def get_config(self):

        return {

            "alpha": self.alpha,

            "beta": self.beta

        }


############################################################
# Serialization Support
############################################################

@tf.keras.utils.register_keras_serializable()
def mdd_mi_lapinn_loss(

    y_true,

    y_pred

):

    loss = MDDMILAPINNLoss()

    return loss(

        y_true,

        y_pred

    )