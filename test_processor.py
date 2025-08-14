#!/usr/bin/env python3
"""
Test script for the ImageProcessor class.
Demonstrates how to use the modular image processing algorithms.
"""

import numpy as np
from pathlib import Path
from image_processor import ImageProcessor


def test_basic_operations():
    """Test basic image processing operations with a synthetic image."""
    print("Testing basic image processing operations...")
    
    # Create a synthetic test image (gradient)
    test_img = np.zeros((100, 100), dtype=np.uint8)
    for i in range(100):
        for j in range(100):
            test_img[i, j] = int((i + j) / 2)
    
    print(f"Test image shape: {test_img.shape}")
    print(f"Test image range: [{test_img.min()}, {test_img.max()}]")
    
    # Test negative transformation
    neg_img = ImageProcessor.apply_negative(test_img)
    print(f"Negative image range: [{neg_img.min()}, {neg_img.max()}]")
    
    # Test brightness adjustment
    bright_img = ImageProcessor.adjust_brightness(test_img, 50)
    print(f"Brightened image range: [{bright_img.min()}, {bright_img.max()}]")
    
    # Test gamma correction
    gamma_img = ImageProcessor.apply_gamma_correction(test_img, 2.0)
    print(f"Gamma corrected image range: [{gamma_img.min()}, {gamma_img.max()}]")
    
    # Test scaling
    down_img = ImageProcessor.downscale_bilinear(test_img, 2)
    print(f"Downscaled image shape: {down_img.shape}")
    
    up_img = ImageProcessor.upscale_bilinear(test_img, 2)
    print(f"Upscaled image shape: {up_img.shape}")
    
    print("Basic operations test completed!\n")


def test_histogram():
    """Test histogram computation."""
    print("Testing histogram computation...")
    
    # Create a simple test image
    test_img = np.random.randint(0, 256, (50, 50), dtype=np.uint8)
    
    # Compute histogram
    hist = ImageProcessor.histogram(test_img)
    print(f"Histogram shape: {hist.shape}")
    print(f"Histogram sum: {hist.sum()}")
    print(f"Total pixels: {test_img.size}")
    
    print("Histogram test completed!\n")


def test_normalization():
    """Test image normalization functions."""
    print("Testing normalization functions...")
    
    # Create test image with values 0-255
    test_img = np.arange(256, dtype=np.uint8).reshape(16, 16)
    
    # Test normalization to [0, 100]
    norm_0_100, vis_0_100 = ImageProcessor.normalize_to_range(test_img, 0, 100)
    print(f"Normalized [0,100] range: [{norm_0_100.min():.2f}, {norm_0_100.max():.2f}]")
    print(f"Visual [0,100] range: [{vis_0_100.min()}, {vis_0_100.max()}]")
    
    # Test normalization to [-1, 1]
    norm_m1_1, vis_m1_1 = ImageProcessor.normalize_to_range(test_img, -1, 1)
    print(f"Normalized [-1,1] range: [{norm_m1_1.min():.2f}, {norm_m1_1.max():.2f}]")
    print(f"Visual [-1,1] range: [{vis_m1_1.min()}, {vis_m1_1.max()}]")
    
    print("Normalization test completed!\n")


def test_rotation():
    """Test image rotation."""
    print("Testing image rotation...")
    
    # Create a simple test image with a pattern
    test_img = np.zeros((50, 50), dtype=np.uint8)
    test_img[20:30, 20:30] = 255  # White square in center
    
    # Test rotation
    rotated = ImageProcessor.rotate_image(test_img, 45)
    print(f"Original image shape: {test_img.shape}")
    print(f"Rotated image shape: {rotated.shape}")
    
    print("Rotation test completed!\n")


def main():
    """Run all tests."""
    print("=" * 50)
    print("ImageProcessor Class Test Suite")
    print("=" * 50)
    
    try:
        test_basic_operations()
        test_histogram()
        test_normalization()
        test_rotation()
        
        print("=" * 50)
        print("All tests completed successfully!")
        print("=" * 50)
        
    except Exception as e:
        print(f"Test failed with error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
