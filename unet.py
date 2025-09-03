import tensorflow as tf
from tensorflow.keras.layers import Conv2D, Lambda, Conv2DTranspose, BatchNormalization, Activation, Flatten, Dense, Input, MaxPooling2D, Add, Reshape, concatenate, AveragePooling2D, Multiply, GlobalAveragePooling2D, UpSampling2D, MaxPool2D, Softmax, Concatenate
from tensorflow.keras.models import Model
import numpy as np

@tf.keras.utils.register_keras_serializable()
def sqrt_loss(y_true, y_pred):
    def get_bayer_ccm() -> np.ndarray:
        # Return Bayer colour matrix.
        ccm = np.array([[2, -1, 0], [-0.5, 2, -0.5], [0, -1, 2]])
        ccm = ccm[2::-1, 2::-1]  # Get 3x3 matrix with R and B swapped
        ccm_bayer = np.zeros((4, 4))

        ccm_bayer[0, 0] = ccm[0, 0]
        ccm_bayer[0, 1] = ccm_bayer[0, 2] = ccm[0, 1] / 2
        ccm_bayer[0, 3] = ccm[0, 2]
        ccm_bayer[1, 0] = ccm[1, 0]
        ccm_bayer[1, 1] = ccm[1, 1]
        ccm_bayer[1, 3] = ccm[1, 2]
        ccm_bayer[2, 0] = ccm[1, 0]
        ccm_bayer[2, 2] = ccm[1, 1]
        ccm_bayer[2, 3] = ccm[1, 2]
        ccm_bayer[3, 0] = ccm[2, 0]
        ccm_bayer[3, 1] = ccm_bayer[3, 2] = ccm[2, 1] / 2
        ccm_bayer[3, 3] = ccm[2, 2]

        return ccm_bayer

    # Apply a CCM here.
    ccm_bayer = get_bayer_ccm()
    y_true = y_true @ np.transpose(ccm_bayer)
    y_pred = y_pred @ np.transpose(ccm_bayer)
    # Clipping to [0, 1] happens below.

    # Apply some fake gamma here.
    y_true = tf.maximum(y_true, 1e-8) #tf.clip_by_value(y_true, 1e-8, 1)
    y_pred = tf.maximum(y_pred, 1e-8) #tf.clip_by_value(y_pred, 1e-8, 1)
    y_true = tf.image.adjust_gamma(y_true, 1.0/2.2)  #tf.sqrt(y_true + 1e-6)
    y_pred = tf.image.adjust_gamma(y_pred, 1.0/2.2)  #tf.sqrt(y_pred + 1e-6)

    diff = y_pred - y_true
    abs = tf.abs(diff)
    sqrt = tf.sqrt(abs + 1e-6)

    mean_sqrt = tf.reduce_mean(sqrt)
    return mean_sqrt

def create_unet(num_filters=32, scaling_factors=[1, 2, 2, 2]):
    input = Input(shape=(256, 256, 4))
    add = input

    adds = []
    for downscale in scaling_factors:
        x_skip = Conv2D(num_filters, kernel_size=3, strides=downscale, padding='same', activation='relu')(add)
        intermediate_filters = num_filters #* 2 if downscale > 1 else num_filters
        x = Conv2D(intermediate_filters, kernel_size=3, strides=1, padding='same', activation='relu')(x_skip)
        x = Conv2D(num_filters, kernel_size=3, strides=1, padding='same', activation='relu')(x)
        add = Add()([x_skip, x])
        adds = [add] + adds

    adds = adds[1:]
    for upscale in scaling_factors[:0:-1]:
        x = Conv2DTranspose(filters=num_filters, kernel_size=1, strides=upscale, padding='same')(add)
        x = Concatenate(axis=3)([adds[0], x])
        adds = adds[1:]
        x_skip = Conv2D(num_filters, kernel_size=3, strides=1, padding='same', activation='relu')(x)
        x = Conv2D(num_filters, kernel_size=3, strides=1, padding='same', activation='relu')(x_skip)
        x = Conv2D(num_filters, kernel_size=3, strides=1, padding='same', activation='relu')(x)
        add = Add()([x_skip, x])

    x = Conv2D(num_filters, kernel_size=3, strides=scaling_factors[0], padding='same', activation='relu')(add)
    x = Conv2D(4, kernel_size=3, padding='same', activation=None)(x)
    output = Add()([input, x])
    model = Model(inputs=[input], outputs=[output])
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-03), loss=sqrt_loss)
    model.summary(expand_nested=True)
    return model
