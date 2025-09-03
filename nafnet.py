import tensorflow as tf
from tensorflow.keras import layers, Model
from tensorflow.keras.layers import Layer, LayerNormalization, Conv2D, DepthwiseConv2D, Dense, Dropout, GlobalAveragePooling2D
from typing import List, Tuple, Union, Sequence, Optional
import numpy as np

@tf.keras.utils.register_keras_serializable()
class SimpleGate(layers.Layer):
    """Simple gating mechanism that splits input channels and multiplies them."""
    def __init__(self, **kwargs):
        super(SimpleGate, self).__init__(**kwargs)

    def call(self, inputs: tf.Tensor, **kwargs):
        x1, x2 = tf.split(inputs, num_or_size_splits=2, axis=-1)
        return x1 * x2

@tf.keras.utils.register_keras_serializable()
class ChannelAttention(layers.Layer):
    """Channel attention mechanism using global average pooling."""
    def __init__(self, filters: int, **kwargs):
        super(ChannelAttention, self).__init__(**kwargs)
        self.filters = filters
        self.avg_pool = GlobalAveragePooling2D(keepdims=True)
        self.conv = Conv2D(filters=filters, kernel_size=1, strides=1, padding='VALID')

    def call(self, inputs: tf.Tensor, **kwargs):
        attention = self.avg_pool(inputs)
        attention = self.conv(attention)
        return attention * inputs

    def get_config(self):
        config = super(ChannelAttention, self).get_config()
        config.update({
            'filters': self.filters
        })
        return config

@tf.keras.utils.register_keras_serializable()
class NAFBlock(layers.Layer):
    """NAF (Non-linear Activation Free) block with spatial and channel branches."""
    def __init__(
        self,
        filters: int,
        dropout_rate: float = 0.0,
        **kwargs
    ):
        super(NAFBlock, self).__init__(**kwargs)
        self.filters = filters
        self.dropout_rate = dropout_rate

        # Spatial branch
        self.spatial_branch = tf.keras.Sequential([
            LayerNormalization(),
            Conv2D(filters=filters * 2, kernel_size=1, strides=1, padding='VALID'),
            DepthwiseConv2D(kernel_size=3, strides=1, padding='SAME'),
            SimpleGate(),
            ChannelAttention(filters=filters),
            Conv2D(filters=filters, kernel_size=1, strides=1, padding='VALID'),
            Dropout(dropout_rate)
        ])

        # Channel branch
        self.channel_branch = tf.keras.Sequential([
            LayerNormalization(),
            Conv2D(filters=filters * 2, kernel_size=1, strides=1, padding='VALID'),
            SimpleGate(),
            Conv2D(filters=filters, kernel_size=1, strides=1, padding='VALID'),
            Dropout(dropout_rate)
        ])

        # Learnable scaling factors
        self.beta = self.add_weight(
            name='beta',
            shape=(1, 1, 1, filters),
            initializer='zeros',
            trainable=True
        )
        self.gamma = self.add_weight(
            name='gamma',
            shape=(1, 1, 1, filters),
            initializer='zeros',
            trainable=True
        )

    def call(self, inputs: tf.Tensor, **kwargs):
        # Spatial branch
        x = self.spatial_branch(inputs) * self.beta + inputs
        # Channel branch
        x = self.channel_branch(x) * self.gamma + x
        return x

    def get_config(self):
        config = super(NAFBlock, self).get_config()
        config.update({
            'filters': self.filters,
            'dropout_rate': self.dropout_rate
        })
        return config

@tf.keras.utils.register_keras_serializable()
class PixelShuffle(layers.Layer):
    """Pixel shuffle layer for upsampling."""
    def __init__(self, upscale_factor: int, **kwargs):
        super(PixelShuffle, self).__init__(**kwargs)
        self.upscale_factor = upscale_factor

    def call(self, inputs: tf.Tensor, **kwargs):
        return tf.nn.depth_to_space(inputs, self.upscale_factor)

    def get_config(self):
        config = super(PixelShuffle, self).get_config()
        config.update({
            'upscale_factor': self.upscale_factor
        })
        return config

@tf.keras.utils.register_keras_serializable()
class NAFNet(Model):
    """Simplified NAFNet architecture for image denoising."""
    def __init__(
        self,
        width: int = 32,
        num_middle_blocks: int = 1,
        num_enc_blocks: List[int] = [1, 1, 1, 4],
        num_dec_blocks: List[int] = [1, 1, 1, 1],
        dropout_rate: float = 0.0,
        **kwargs
    ):
        # Store parameters
        self.width = width
        self.num_middle_blocks = num_middle_blocks
        self.num_enc_blocks = num_enc_blocks
        self.num_dec_blocks = num_dec_blocks
        self.dropout_rate = dropout_rate

        # Define input layer - changed to 4 channels (B, Gb, Gr, R)
        inputs = tf.keras.layers.Input(shape=(None, None, 4), name='input_layer')

        # Input/output convolutions
        self.rgb_to_features = Conv2D(
            filters=width,
            kernel_size=3,
            strides=1,
            padding='SAME'
        )
        self.features_to_rgb = Conv2D(
            filters=4,  # 4 channels output (B, Gb, Gr, R)
            kernel_size=3,
            strides=1,
            padding='SAME'
        )

        # Initialize all other layers
        self.encoders = []
        self.downsample = []
        for i, num_blocks in enumerate(num_enc_blocks):
            # NAF blocks
            self.encoders.append(
                tf.keras.Sequential([
                    NAFBlock(width * (2 ** i), dropout_rate)
                    for _ in range(num_blocks)
                ])
            )
            # Downsample
            self.downsample.append(
                Conv2D(
                    width * (2 ** (i + 1)),
                    kernel_size=2,
                    strides=2,
                    padding='SAME'
                )
            )

        # Middle blocks
        self.middle = tf.keras.Sequential([
            NAFBlock(width * (2 ** len(num_enc_blocks)), dropout_rate)
            for _ in range(num_middle_blocks)
        ])

        # Decoder blocks
        self.decoders = []
        self.upsample = []
        for i, num_blocks in enumerate(num_dec_blocks):
            # Upsample
            self.upsample.append(
                tf.keras.Sequential([
                    Conv2D(
                        width * (2 ** (len(num_enc_blocks) - i) * 2),
                        kernel_size=1,
                        strides=1,
                        padding='VALID'
                    ),
                    PixelShuffle(2)
                ])
            )
            # NAF blocks
            self.decoders.append(
                tf.keras.Sequential([
                    NAFBlock(width * (2 ** (len(num_enc_blocks) - (i + 1))), dropout_rate)
                    for _ in range(num_blocks)
                ])
            )

        # Build the model by running a forward pass
        outputs = self.call(inputs)
        super(NAFNet, self).__init__(inputs=inputs, outputs=outputs, **kwargs)

    def call(self, inputs: tf.Tensor, **kwargs):
        # Encoder
        x = self.rgb_to_features(inputs)
        encoder_outputs = []

        for encoder, downsample in zip(self.encoders, self.downsample):
            x = encoder(x)
            encoder_outputs.append(x)
            x = downsample(x)

        # Middle
        x = self.middle(x)

        # Decoder with skip connections
        for upsample, decoder, skip in zip(self.upsample, self.decoders, encoder_outputs[::-1]):
            x = upsample(x)
            x = x + skip
            x = decoder(x)

        # Output
        x = self.features_to_rgb(x)
        return x + inputs

    def get_config(self):
        config = super(NAFNet, self).get_config()
        config.update({
            'width': self.width,
            'num_middle_blocks': self.num_middle_blocks,
            'num_enc_blocks': self.num_enc_blocks,
            'num_dec_blocks': self.num_dec_blocks,
            'dropout_rate': self.dropout_rate
        })
        return config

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

def create_nafnet(
    width: int = 32,
    num_middle_blocks: int = 1,
    num_enc_blocks: List[int] = [1, 1, 1, 4],
    num_dec_blocks: List[int] = [1, 1, 1, 1],
    dropout_rate: float = 0.0
) -> Model:
    """
    Create a NAFNet model for image denoising.

    Args:
        width: Base number of channels (default: 32)
        num_middle_blocks: Number of blocks in the middle stage (default: 1)
        num_enc_blocks: Number of blocks in each encoder stage (default: [1, 1, 1, 4])
        num_dec_blocks: Number of blocks in each decoder stage (default: [1, 1, 1, 1])
        dropout_rate: Dropout rate for regularization (default: 0.0)

    Returns:
        Compiled NAFNet model
    """
    model = NAFNet(
        width=width,
        num_middle_blocks=num_middle_blocks,
        num_enc_blocks=num_enc_blocks,
        num_dec_blocks=num_dec_blocks,
        dropout_rate=dropout_rate
    )

    model.summary()

    # Compile with MAE loss
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=5e-4),
        loss=sqrt_loss
    )

    return model