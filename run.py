import time
from patch_dataset import find_image_pairs, create_datasets_from_root
from nafnet import create_nafnet
from unet import create_unet
import tensorflow as tf
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau, TensorBoard
from tensorflow.keras import Model
from ai_edge_litert.interpreter import Interpreter
from typing import List, Optional, Union
import numpy as np
from PIL import Image
import os
import shutil
from dng import Dng

def calculate_psnr(img1: np.ndarray, img2: np.ndarray) -> float:
    """Calculate PSNR between two images."""
    return tf.image.psnr(img1, img2, max_val=65535.0).numpy()

def calculate_ssim(img1: np.ndarray, img2: np.ndarray) -> float:
    """Calculate SSIM between two images."""
    return tf.image.ssim(img1, img2, max_val=65535.0).numpy()

def denoise_dng(
    model: Model,
    dng_noisy: Dng,
    overlap_pixels: int = 16
) -> None:
    """`
    Denoise a DNG image using a trained model.

    The Dng is updated to contain the denoised image.
    """
    bayer_planes_noisy = dng_noisy.get_bayer_planes()
    if model:
        bayer_planes_denoised = process_image_in_patches(
            model=model,
            image=bayer_planes_noisy,
            overlap_pixels=overlap_pixels
        )
    else:
        bayer_planes_denoised = bayer_planes_noisy
    dng_noisy.set_bayer_planes(bayer_planes_denoised)

def process_patches_with_tflite(
    interpreter: Interpreter,
    patches: np.ndarray
) -> np.ndarray:
    """
    Process patches through a TFLite interpreter.

    Args:
        interpreter: The TFLite interpreter
        patches: Array of patches to process, shape (n_patches, 256, 256, 3)

    Returns:
        Processed patches array with same shape as input
    """
    # Get input and output tensors
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    # Check if model is quantized (INT8)
    is_quantized = input_details[0]['dtype'] == np.int8
    print(input_details)

    # Process patches one by one for TFLite
    processed_patches = []
    for patch in patches:
        # Scale input for INT8 models
        if is_quantized:
            input_scale = input_details[0]['quantization'][0]
            input_zero_point = input_details[0]['quantization'][1]
            patch = patch / input_scale + input_zero_point
            patch = np.array(patch).astype(np.int8)

        # Set input tensor
        interpreter.set_tensor(input_details[0]['index'], np.expand_dims(patch, 0))

        # Run inference
        interpreter.invoke()

        # Get output tensor
        output = interpreter.get_tensor(output_details[0]['index'])

        # De-scale output for INT8 models
        if is_quantized:
            output_scale = output_details[0]['quantization'][0]
            output_zero_point = output_details[0]['quantization'][1]
            output = (output.astype(np.float32) - output_zero_point) * output_scale

        processed_patches.append(output[0])

    return np.array(processed_patches)

def process_image_in_patches(
    model: Union[Model, Interpreter],
    image: np.ndarray,
    overlap_pixels: int = 0
) -> np.ndarray:
    """
    Process an image by breaking it into patches, running them through the model,
    and reassembling the processed patches into a complete image with linear blending
    in overlap regions.

    Args:
        model: The trained model (either Keras Model or TFLite Interpreter)
        image: Input image as a numpy array
        overlap_pixels: Number of pixels to overlap between patches (default: 0)

    Returns:
        Processed image as a numpy array
    """
    # Convert to tensorflow tensor
    img = tf.convert_to_tensor(image)

    # Get image dimensions
    height = img.shape[0]
    width = img.shape[1]

    # Calculate stride (256 - overlap)
    stride = 256 - overlap_pixels

    # Calculate the number of patches in each dimension, allowing an extra possibly imcomplete patch
    # at the end of each dimension.
    num_patches_w = (width + stride - 1) // stride
    num_patches_h = (height + stride - 1) // stride

    # Calculate the padded dimensions of the image to allow for those incomplete patches.
    width_padded = (num_patches_w - 1) * stride + 256
    height_padded = (num_patches_h - 1) * stride + 256

    # Pad the image with extra copies of the last column and row to allow for incomplete patches
    # at the end of each dimension.
    img_padded = np.zeros((height_padded, width_padded, image.shape[-1]), dtype=np.float32)
    img_padded[:height, :width, :] = image
    # Pad the image out using a reflection of the original.
    img_padded[:, width:] = img_padded[:, width - 2:width - 2 - (width_padded - width):-1]
    img_padded[height:] = img_padded[height - 2:height - 2 - (height_padded - height):-1, :]

    # Extract patches
    patches = tf.image.extract_patches(
        images=tf.expand_dims(img_padded, 0),
        sizes=[1, 256, 256, 1],
        strides=[1, stride, stride, 1],
        rates=[1, 1, 1, 1],
        padding='VALID'
    )

    # Reshape patches to (n_patches, 256, 256, channels)
    patches = tf.reshape(patches, [-1, 256, 256, img.shape[-1]])
    print(patches.shape)

    # Process patches through the model
    start_time = time.monotonic()
    if isinstance(model, Model):
        processed_patches = model.predict(patches)
    else:  # TFLite Interpreter
        processed_patches = process_patches_with_tflite(model, patches)
    print(f"Time taken to process patches: {time.monotonic() - start_time:.3f} seconds")

    # Create output image accumulator
    output_img = np.zeros((height_padded, width_padded, img.shape[-1]), dtype=np.float32)

    # Generate weights for linear blending in the overlap regions.
    weights = np.array([1.0] * 256)
    weights[:overlap_pixels] = np.linspace(0.0, 1.0, overlap_pixels)
    weights_left_overlap, weights_top_overlap = np.meshgrid(weights, weights)
    weights_right_overlap, weights_bottom_overlap = np.meshgrid(weights[::-1], weights[::-1])
    weights_left_overlap = weights_left_overlap[..., np.newaxis]
    weights_top_overlap = weights_top_overlap[..., np.newaxis]
    weights_right_overlap = weights_right_overlap[..., np.newaxis]
    weights_bottom_overlap = weights_bottom_overlap[..., np.newaxis]

    for i in range(num_patches_h):
        for j in range(num_patches_w):
            patch_idx = i * num_patches_w + j
            h_start = i * stride
            w_start = j * stride

            patch = processed_patches[patch_idx]
            if i != 0:
                patch = patch * weights_top_overlap
            if i != num_patches_h - 1:
               patch = patch * weights_bottom_overlap
            if j != 0:
                patch = patch * weights_left_overlap
            if j != num_patches_w - 1:
                patch = patch * weights_right_overlap

            output_img[h_start:h_start + 256, w_start:w_start + 256] += patch

    # Remove padding.
    output_img = output_img[:height, :width]

    return output_img

def test(
    model: Model,
    input_dir: str,
    output_file: str = "denoised.png",
    overlap_pixels: int = 16
) -> None:
    """
    Test a trained model on a single image pair and calculate quality metrics.

    This function:
    1. Copies the noisy and ground truth images from input_dir to the current directory
    2. Processes the noisy image through the model
    3. Calculates PSNR and SSIM metrics for both the noisy input and denoised output
    4. Saves the processed image

    Args:
        model: The trained Keras model to use for denoising
        input_dir: Directory containing 'noisy.png' and 'gt.png' image pair
        output_file: Output file name for the denoised image (default: "denoised.png")
        overlap_pixels: Number of pixels to overlap between patches when processing the image (default: 16)

    The function expects:
    - noisy.png: The noisy input image
    - gt.png: The ground truth (clean) image

    Output files created in current directory:
    - noisy.png: Copy of input noisy image
    - gt.png: Copy of input ground truth image
    - output_file: Model's denoised output

    Prints:
    - PSNR and SSIM metrics for both noisy input and denoised output
    """
    # Define file paths
    dng_noisy = Dng(os.path.join(input_dir, "noisy.dng"))
    dng_gt = Dng(os.path.join(input_dir, "gt.dng"))

    rgb_gt = dng_gt.process()
    Dng.save_rgb("gt.png", rgb_gt)

    rgb_noisy = dng_noisy.process()
    Dng.save_rgb("noisy.png", rgb_noisy)

    denoise_dng(model, dng_noisy)
    rgb_denoised = dng_noisy.process()
    Dng.save_rgb(output_file, rgb_denoised)

    # Calculate metrics for noisy input
    noisy_psnr = calculate_psnr(rgb_gt, rgb_noisy)
    noisy_ssim = calculate_ssim(rgb_gt, rgb_noisy)

    # Calculate metrics for denoised output
    output_psnr = calculate_psnr(rgb_gt, rgb_denoised)
    output_ssim = calculate_ssim(rgb_gt, rgb_denoised)

    print(f"Noisy - PSNR: {noisy_psnr:.3f}, SSIM: {noisy_ssim:.4f}")
    print(f"Denoised - PSNR: {output_psnr:.3f}, SSIM: {output_ssim:.4f}")

    return output_psnr, output_ssim

class IncreaseLROnImprovement(tf.keras.callbacks.Callback):
    def __init__(self, factor=1.1, patience=2, monitor='loss', min_delta=1e-4, max_learning_rate=1e-2):
        super(IncreaseLROnImprovement, self).__init__()
        self.factor = factor
        self.patience = patience
        self.monitor = monitor
        self.min_delta = min_delta
        self.max_learning_rate = max_learning_rate
        self.wait = 0
        self.best = float('inf')

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        current = logs.get(self.monitor)
        if current is None:
            return

        if self.best - current > self.min_delta:
            self.wait += 1
            if self.wait >= self.patience:
                old_lr = self.model.optimizer.learning_rate.numpy()
                new_lr = min(old_lr * self.factor, self.max_learning_rate)
                self.model.optimizer.learning_rate.assign(new_lr)
                print(f"\nEpoch {epoch+1}: Improvement detected. Increasing learning rate to {new_lr:.5f}")
                self.wait = 0
                self.best = current
        else:
            self.wait = 0  # reset if no improvement

class StopTrainingOnLowLR(tf.keras.callbacks.Callback):
    def __init__(self, min_lr=1e-6):
        super().__init__()
        self.min_lr = min_lr

    def on_epoch_end(self, epoch, logs=None):
        lr = float(tf.keras.backend.get_value(self.model.optimizer.learning_rate))
        if lr < self.min_lr:
            print(f"\nStopping training: learning rate {lr:.2e} is below the threshold {self.min_lr:.2e}")
            self.model.stop_training = True

def train(
    model: Model,
    epochs: int = 30,
    train_dataloader: tf.data.Dataset = None,
    test_dataloader: tf.data.Dataset = None
) -> None:
    """
    Train a Keras model with the specified parameters.

    Args:n
        model: The Keras model to train
        epochs: Number of epochs to train for (default: 30)
        train_dataloader: Training dataset
        test_dataloader: Validation dataset

    The function sets up the following callbacks:
    - TensorBoard: For monitoring training metrics and visualizing the model graph
    - ReduceLROnPlateau: Reduces learning rate when validation loss plateaus
    - ModelCheckpoint: Saves the best model weights based on validation loss

    If training is interrupted (KeyboardInterrupt), the function will:
    1. Print an interruption message
    2. Load the best weights saved during training
    3. Print the total training time

    Returns:
        None
    """
    if train_dataloader is None:
        train_dataloader = train_dataset
    if test_dataloader is None:
        test_dataloader = test_dataset

    start_time = time.monotonic()

    # Set up callbacks
    tensorboard = TensorBoard(log_dir="logs/model_1", histogram_freq=1, write_graph=True)
    reducelr = ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.333, #0.1
        verbose=1,
        patience=3, #4
        min_delta=0.00001
    )
    increase_lr = IncreaseLROnImprovement(
        monitor='val_loss',
        factor=1.1,
        patience=2,
        min_delta=0.00001,
        max_learning_rate=1e-2
    )

    stop_training = StopTrainingOnLowLR(min_lr=1e-7)

    checkpoint = ModelCheckpoint(
        filepath='best.weights.h5',
        save_freq='epoch',
        verbose=1,
        monitor='val_loss',
        save_weights_only=True,
        save_best_only=True
    )
    callbacks = [tensorboard, reducelr, checkpoint, stop_training] #, increase_lr]

    try:
        model.fit(
            train_dataloader,
            shuffle=True,
            epochs=epochs,
            validation_data=test_dataloader,
            callbacks=callbacks
        )
    except KeyboardInterrupt:
        print("Interrupted - reloading best weights")

    model.load_weights('best.weights.h5')
    end_time = time.monotonic()
    print("Training took:", (end_time - start_time) / 60, "minutes")

def convert_to_tflite(
    model: Model,
    output_path: str,
    representative_dataset: Optional[tf.data.Dataset] = None,
    quantization_type: str = 'fp16'
) -> tf.lite.Interpreter:
    """
    Convert a Keras model to TFLite format and return the loaded TFLite model.

    Args:
        model: The trained Keras model to convert
        output_path: Path where the TFLite model should be saved
        representative_dataset: Optional dataset for quantization calibration. Required for both FP16 and INT8 quantization.
        quantization_type: Type of quantization to apply. Options are 'fp16' or 'int8'. Default is 'int8'.

    Returns:
        tf.lite.Interpreter: The loaded TFLite model interpreter

    Raises:
        ValueError: If representative_dataset is None when quantization is requested
        ValueError: If quantization_type is not 'fp16' or 'int8'
    """
    # Create a concrete function from the Keras model
    concrete_func = tf.function(lambda x: model(x)).get_concrete_function(
        tf.TensorSpec([1, 256, 256, 4], tf.float32)
    )

    # Convert to TFLite format
    converter = tf.lite.TFLiteConverter.from_concrete_functions([concrete_func])

    # Perform quantization if representative dataset is provided
    if representative_dataset is not None:
        if quantization_type not in ['fp16', 'int8']:
            raise ValueError("quantization_type must be either 'fp16' or 'int8'")

        # Configure quantization
        converter.optimizations = [tf.lite.Optimize.DEFAULT]

        if quantization_type == 'fp16':
            converter.target_spec.supported_types = [tf.float16]
        else:  # int8
            # Seems to work slightly better if we have float inputs/outputs.
            converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
            converter.inference_input_type = tf.int8 #tf.float32
            converter.inference_output_type = tf.int8 #tf.float32

        # Define representative dataset generator
        def representative_data_gen():
            for batch in representative_dataset.take(10):  # Use 10 batches for calibration
                    yield [batch[0]]

        converter.representative_dataset = representative_data_gen

    # Convert the model
    tflite_model = converter.convert()

    # Save the model
    with open(output_path, 'wb') as f:
        f.write(tflite_model)

    print(f"Model converted and saved to {output_path}")

    # Load and return the TFLite model
    interpreter = Interpreter(model_path=output_path, num_threads=16)
    interpreter.allocate_tensors()

    return interpreter

def load_model(model_path: str) -> Union[Model, tf.lite.Interpreter]:
    """
    Load a model from a file, supporting both Keras (.keras) and TFLite (.tflite) formats.

    Args:
        model_path: Path to the model file. Must end in either .keras (Keras) or .tflite (TFLite)

    Returns:
        Either a Keras Model or a TFLite Interpreter, depending on the file extension

    Raises:
        ValueError: If the file extension is not .keras or .tflite
    """
    if model_path.endswith('.keras'):
        # Load Keras model
        return tf.keras.models.load_model(model_path)
    elif model_path.endswith('.tflite'):
        # Load TFLite model
        interpreter = Interpreter(model_path=model_path, num_threads=16)
        interpreter.allocate_tensors()
        return interpreter
    else:
        raise ValueError("Model file must end in .keras (Keras) or .tflite (TFLite)")

class Trainer:
    """
    Base class for training models.

    Runs a given number of epochs of training on a model, repeating this a nunber of
    times for a fresh instance of the model. Each time the trained model has improved
    on all previous ones, it is saved.

    Subclasses must implement the model_type and create_model methods.

    Args:
        train_dataset: The training dataset.
        test_dataset: The test dataset.
        test_path: The path to a test image that will be processed.
    """
    def __init__(self, train_dataset, test_dataset,
                 test_path="/home/davidp/denoise/datasets/PI_RAW/Data/cabinet_H_2/imx219_ag12_test"):
        self.train_dataset = train_dataset
        self.test_dataset = test_dataset
        self.test_path = test_path

    @property
    def model_type(self):
        raise NotImplementedError("Subclasses must implement the model_type property")

    def create_model(self):
        raise NotImplementedError("Subclasses must implement the create_model method")

    def train(self, epochs=200, N=20):
        """
        Run N iterations of training, saving the model each time we see an improvement.
        Record all the results to a file.

        Args:
            epochs: The number of epochs to train each model for.
            N: The number of models to create and train.
        """
        # Create models directory if it doesn't exist
        os.makedirs("models", exist_ok=True)

        best_psnr = 0.0
        best_ssim = 0.0
        filename = f"{self.model_type}.txt"
        with open(filename, "w") as f:
            f.write("Iteration:\tPSNR\tSSIM\tImprovement?\n")

        for i in range(N):
            model = self.create_model()
            train(model, epochs, self.train_dataset, self.test_dataset)
            psnr, ssim = test(model, self.test_path)
            if psnr > best_psnr:
                best_psnr = psnr
                model.save(f"models/{self.model_type}_{i}.keras")
                with open(filename, "a") as f:
                    f.write(f"{i}:\t{psnr}\t{ssim}\tIMPROVEMENT!\n")
            else:
                with open(filename, "a") as f:
                    f.write(f"{i}:\t{psnr}\t{ssim}\tNo improvement\n")

if __name__ == "__main__":
    dataset_path = "/home/davidp/denoise/datasets/SIDD_PI_RAW"
    input_path = dataset_path + "/PI_RAW/Data/cabinet_H_2/imx219_ag12_test"

    # Create datasets with smaller batch size and enable parallel processing
    train_dataset, test_dataset = create_datasets_from_root(
        dataset_path,
        patch_size=256,
        overlap_pixels=0,
        batch_size=16  # Reduced batch size
    )

    class UnetTrainer(Trainer):
        @property
        def model_type(self):
            return "unet"

        def create_model(self):
            return create_unet(num_filters=48)

    trainer = UnetTrainer(train_dataset, test_dataset, test_path=input_path)
    #trainer.train(epochs=200, N=30)
