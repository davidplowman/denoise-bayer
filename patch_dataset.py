import tensorflow as tf
import numpy as np
from pathlib import Path
import random
import os
from typing import List, Tuple, Dict, Optional
import rawpy
from dng import Dng

def _load_raw_file(filename):
    """Internal function to load a raw file using rawpy."""
    filename = filename.numpy().decode('utf-8')

    if filename.endswith(".npy"):
        print(f"Loading npy file {filename}")
        # The npy files contain the raw pixel data that we want, but we need to package them in
        # DNG template which understands and can manimpulate it. We should have just such a template
        # named "noisy.dng".
        if filename.endswith("noisy.npy"):
            filename_dng = filename.replace("noisy.npy", "noisy.dng")
        else:
            filename_dng = filename.replace("gt.npy", "noisy.dng")
        if not os.path.exists(filename_dng):
            raise FileNotFoundError(f"DNG file {filename_dng} not found")
        dng = Dng(filename_dng)

        raw_data = np.load(filename)
        h, w = dng.raw_array.shape
        raw_data = raw_data[:h, :w]
        dng.raw_array[...] = raw_data
    else:
        print(f"Loading dng file {filename}")
        dng = Dng(filename)
    
    # Get the raw data as 4 Bayer planes. These are already normalised floating point values.
    raw_data = dng.get_bayer_planes()
    
    # Close the Dng object to free resources
    dng.close()
    
    return raw_data

def load_and_preprocess_image(image_path: str) -> tf.Tensor:
    """Load and preprocess a single image from a DNG file using rawpy."""
    return tf.py_function(
        _load_raw_file,
        [image_path],
        tf.float32
    )

def load_image_pair(sample_path: str, ground_truth_path: str) -> Tuple[tf.Tensor, tf.Tensor]:
    """
    Load and preprocess a pair of sample and ground truth images.
    
    Args:
        sample_path: Path to the noisy/sample image
        ground_truth_path: Path to the clean/ground truth image
    
    Returns:
        Tuple of (sample_image, ground_truth_image)
    """
    sample = load_and_preprocess_image(sample_path)
    ground_truth = load_and_preprocess_image(ground_truth_path)
    return sample, ground_truth

def create_patches(image: tf.Tensor, patch_size: int = 256, overlap_pixels: int = 0) -> tf.Tensor:
    """
    Divide an image into overlapping patches of specified size.
    
    Args:
        image: Input image tensor
        patch_size: Size of patches to extract (default: 256)
        overlap_pixels: Number of pixels to overlap between patches (default: 0)
    
    Returns:
        Tensor of patches with shape (n_patches, patch_size, patch_size, channels)
    """
    # Get image dimensions
    height = tf.shape(image)[0]
    width = tf.shape(image)[1]
    
    # Calculate stride (patch_size - overlap)
    stride = patch_size - overlap_pixels
    
    # Reshape the image into patches
    patches = tf.image.extract_patches(
        images=tf.expand_dims(image, 0),
        sizes=[1, patch_size, patch_size, 1],
        strides=[1, stride, stride, 1],
        rates=[1, 1, 1, 1],
        padding='VALID'
    )
    
    # Reshape patches to (n_patches, patch_size, patch_size, channels)
    patches = tf.reshape(patches, [-1, patch_size, patch_size, tf.shape(image)[-1]])
    print(patches.shape)
    return patches

def create_patch_pairs(sample: tf.Tensor, ground_truth: tf.Tensor, 
                      patch_size: int = 256, overlap_pixels: int = 0) -> Tuple[tf.Tensor, tf.Tensor]:
    """
    Create corresponding patches from sample and ground truth images.
    
    Args:
        sample: Sample/noisy image
        ground_truth: Ground truth/clean image
        patch_size: Size of patches to extract
        overlap_pixels: Number of pixels to overlap between patches
    
    Returns:
        Tuple of (sample_patches, ground_truth_patches)
    """
    sample_patches = create_patches(sample, patch_size, overlap_pixels)
    ground_truth_patches = create_patches(ground_truth, patch_size, overlap_pixels)
    return sample_patches, ground_truth_patches

def create_dataset_from_image_pairs(
    image_pairs: List[Tuple[str, str]],
    patch_size: int = 256,
    overlap_pixels: int = 0,
    train_split: float = 0.8,
    batch_size: int = 32,
    seed: int = 42,
    cache_path: Optional[str] = None
) -> Tuple[tf.data.Dataset, tf.data.Dataset]:
    """
    Create training and test datasets from pairs of sample and ground truth images.
    Patches from all images are mixed and split into train/test sets.
    
    Args:
        image_pairs: List of (sample_path, ground_truth_path) tuples
        patch_size: Size of patches to extract (default: 256)
        overlap_pixels: Number of pixels to overlap between patches (default: 0)
        train_split: Proportion of data to use for training (default: 0.8)
        batch_size: Number of patches per batch (default: 32)
        seed: Random seed for reproducibility
        cache_path: Optional path to save/load the processed dataset
    
    Returns:
        Tuple of (train_dataset, test_dataset) where each dataset yields
        (sample_patches, ground_truth_patches) pairs
    """
    # If cache_path is provided and exists, try to load the dataset
    if cache_path and Path(cache_path).exists():
        print(f"Loading cached dataset from {cache_path}")
        dataset = tf.data.Dataset.load(cache_path)
        with open(os.path.join(cache_path, "size.txt"), "r") as f:
            total_patches = int(f.read())
        print(f"Total patches: {total_patches}")
        train_size = int(total_patches * train_split)
        train_dataset = dataset.take(train_size)
        test_dataset = dataset.skip(train_size)
        train_dataset = train_dataset.batch(batch_size)
        test_dataset = test_dataset.batch(batch_size)
        train_dataset = train_dataset.prefetch(tf.data.AUTOTUNE)
        test_dataset = test_dataset.prefetch(tf.data.AUTOTUNE)
        return train_dataset, test_dataset
    
    # Set random seed for reproducibility
    random.seed(seed)
    tf.random.set_seed(seed)
    
    # Create a dataset from all image pairs
    dataset = tf.data.Dataset.from_tensor_slices(image_pairs)
    
    # Load and preprocess image pairs
    dataset = dataset.map(lambda pair: load_image_pair(pair[0], pair[1]),
                         num_parallel_calls=tf.data.AUTOTUNE)
    dataset = dataset.cache()  # Cache the loaded images
    
    # Create patches for each image pair
    dataset = dataset.map(lambda x, y: create_patch_pairs(x, y, patch_size, overlap_pixels),
                         num_parallel_calls=tf.data.AUTOTUNE)
    
    # Unbatch to get individual patches
    dataset = dataset.unbatch()
    
    # Count total patches before splitting
    print("Counting patches...")
    total_patches = sum(1 for _ in dataset)
    print(f"Total number of patches: {total_patches}")
    
    # Recreate dataset since we consumed it during counting
    dataset = tf.data.Dataset.from_tensor_slices(image_pairs)
    dataset = dataset.map(lambda pair: load_image_pair(pair[0], pair[1]),
                         num_parallel_calls=tf.data.AUTOTUNE)
    dataset = dataset.map(lambda x, y: create_patch_pairs(x, y, patch_size, overlap_pixels),
                         num_parallel_calls=tf.data.AUTOTUNE)
    dataset = dataset.unbatch()
    
    # Shuffle the dataset before splitting
    dataset = dataset.shuffle(buffer_size=10000, seed=seed)
    
    # Calculate split sizes
    train_size = int(total_patches * train_split)
    test_size = total_patches - train_size
    print(f"Training patches: {train_size}")
    print(f"Test patches: {test_size}")
    
    # Split into train and test
    train_dataset = dataset.take(train_size)
    test_dataset = dataset.skip(train_size).take(test_size)
    
    # Batch the patches
    train_dataset = train_dataset.batch(batch_size)
    test_dataset = test_dataset.batch(batch_size)
    
    # If cache_path is provided, save the dataset
    if cache_path:
        print(f"Saving dataset to {cache_path}")
        dataset.save(cache_path)
        with open(os.path.join(cache_path, "size.txt"), "w") as f:
            f.write(f"{total_patches}")
        print(f"Saved dataset to {cache_path}")
    
    return train_dataset, test_dataset

def find_image_pairs(
    root_dir: str,
    noisy_filenames: List[str] = ["noisy.npy", "noisy.dng"],
    gt_filenames: List[str] = ["gt.npy", "gt.dng"]
) -> List[Tuple[str, str]]:
    """
    Recursively find pairs of noisy and ground truth images in a directory structure.
    Looks for matching pairs of files from the provided filename lists.
    
    Args:
        root_dir: Root directory to start searching from
        noisy_filenames: List of possible filenames for noisy/sample images
        gt_filenames: List of possible filenames for ground truth images
    
    Returns:
        List of (sample_path, ground_truth_path) tuples
    
    Example directory structure:
    root_dir/
        scene1/
            input.dng
            clean.dng
        scene2/
            noisy.dng
            ground_truth.dng
    """
    image_pairs: List[Tuple[str, str]] = []
    
    # Recursively walk through all directories, following symlinks
    for dir_path, _, _ in os.walk(root_dir, followlinks=True):
        # Try to find a matching pair of files
        for noisy_name in noisy_filenames:
            noisy_path = os.path.join(dir_path, noisy_name)
            if os.path.exists(noisy_path):
                # Look for corresponding ground truth file
                for gt_name in gt_filenames:
                    gt_path = os.path.join(dir_path, gt_name)
                    if os.path.exists(gt_path):
                        image_pairs.append((noisy_path, gt_path))
                        break
                break  # Found a noisy file, no need to check other noisy filenames
    
    if not image_pairs:
        raise ValueError(
            f"No image pairs found in {root_dir}. "
            f"Expected to find pairs of files with names from:\n"
            f"Noisy: {noisy_filenames}\n"
            f"Ground truth: {gt_filenames}"
        )
    
    return image_pairs

def create_datasets_from_root(
    root_dir: str,
    patch_size: int = 256,
    overlap_pixels: int = 128,
    train_split: float = 0.8,
    batch_size: int = 16,
    seed: int = 42,
    noisy_filenames: List[str] = ["noisy.npy", "noisy.dng"],
    gt_filenames: List[str] = ["gt.npy", "gt.dng"]
) -> Tuple[tf.data.Dataset, tf.data.Dataset]:
    """
    Helper function that finds image pairs in a directory and creates train/test datasets.
    """
    # Find all image pairs in the directory
    image_pairs = find_image_pairs(root_dir, noisy_filenames, gt_filenames)
    print(f"Found {len(image_pairs)} image pairs")
    
    # Create the datasets using create_dataset_from_image_pairs
    return create_dataset_from_image_pairs(
        image_pairs,
        patch_size=patch_size,
        overlap_pixels=overlap_pixels,
        train_split=train_split,
        batch_size=batch_size,
        seed=seed,
        cache_path=f"{root_dir}/dataset_cache"
    )

# Example usage
if __name__ == "__main__":
    # Example: Get datasets from a root directory
    root_dir = "/home/davidp/denoise/datasets/SIDD_PI_RAW"

    # Create datasets with no overlap between patches and batch size of 16
    train_dataset, test_dataset = create_datasets_from_root(
        root_dir,
        patch_size=256,
        overlap_pixels=0,
        batch_size=16
        )
    
    # Print dataset information
    print("\nTraining dataset:")
    for sample_batch, ground_truth_batch in train_dataset.take(1):
        print(f"Sample batch shape: {sample_batch.shape}")
        print(f"Ground truth batch shape: {ground_truth_batch.shape}")
    
    print("\nTest dataset:")
    for sample_batch, ground_truth_batch in test_dataset.take(1):
        print(f"Sample batch shape: {sample_batch.shape}")
        print(f"Ground truth batch shape: {ground_truth_batch.shape}") 