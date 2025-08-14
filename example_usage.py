#!/usr/bin/env python3
"""
Example usage of the ImageProcessor class.
This script demonstrates how to use individual image processing methods.
"""

import numpy as np
from pathlib import Path
from image_processor import ImageProcessor


def example_individual_operations():
    """Example of using individual ImageProcessor methods."""
    print("Example: Individual Image Processing Operations")
    print("-" * 50)
    
    # Create a simple test image (gradient)
    print("Creating test image...")
    test_img = np.zeros((100, 100), dtype=np.uint8)
    for i in range(100):
        for j in range(100):
            test_img[i, j] = int((i + j) / 2)
    
    print(f"Test image created: {test_img.shape}, range [{test_img.min()}, {test_img.max()}]")
    
    # Example 1: Apply negative transformation
    print("\n1. Applying negative transformation...")
    negative_img = ImageProcessor.apply_negative(test_img)
    print(f"   Negative image range: [{negative_img.min()}, {negative_img.max()}]")
    
    # Example 2: Adjust brightness
    print("\n2. Adjusting brightness...")
    bright_img = ImageProcessor.adjust_brightness(test_img, 50)
    dark_img = ImageProcessor.adjust_brightness(test_img, -50)
    print(f"   Brightened image range: [{bright_img.min()}, {bright_img.max()}]")
    print(f"   Darkened image range: [{dark_img.min()}, {dark_img.max()}]")
    
    # Example 3: Gamma correction
    print("\n3. Applying gamma correction...")
    gamma_1_5 = ImageProcessor.apply_gamma_correction(test_img, 1.5)  # Darken
    gamma_0_7 = ImageProcessor.apply_gamma_correction(test_img, 0.7)  # Brighten
    print(f"   Gamma 1.5 (darken) range: [{gamma_1_5.min()}, {gamma_1_5.max()}]")
    print(f"   Gamma 0.7 (brighten) range: [{gamma_0_7.min()}, {gamma_0_7.max()}]")
    
    # Example 4: Scaling
    print("\n4. Scaling operations...")
    down_img = ImageProcessor.downscale_bilinear(test_img, 2)
    up_img = ImageProcessor.upscale_bilinear(test_img, 2)
    print(f"   Downscaled by 2: {down_img.shape}")
    print(f"   Upscaled by 2: {up_img.shape}")
    
    # Example 5: Rotation
    print("\n5. Rotation...")
    rotated_img = ImageProcessor.rotate_image(test_img, 45)
    print(f"   Rotated 45°: {rotated_img.shape}")
    
    # Example 6: Normalization
    print("\n6. Normalization...")
    norm_0_100, vis_0_100 = ImageProcessor.normalize_to_range(test_img, 0, 100)
    norm_m1_1, vis_m1_1 = ImageProcessor.normalize_to_range(test_img, -1, 1)
    print(f"   Normalized to [0,100]: [{norm_0_100.min():.2f}, {norm_0_100.max():.2f}]")
    print(f"   Normalized to [-1,1]: [{norm_m1_1.min():.2f}, {norm_m1_1.max():.2f}]")
    
    print("\nAll examples completed successfully!")


def example_batch_processing():
    """Example of batch processing multiple images."""
    print("\n\nExample: Batch Processing")
    print("-" * 50)
    
    # Create multiple test images with different patterns
    images = []
    names = []
    
    # Image 1: Gradient
    img1 = np.zeros((50, 50), dtype=np.uint8)
    for i in range(50):
        for j in range(50):
            img1[i, j] = int((i + j) / 2)
    images.append(img1)
    names.append("gradient")
    
    # Image 2: Random noise
    img2 = np.random.randint(0, 256, (50, 50), dtype=np.uint8)
    images.append(img2)
    names.append("random")
    
    # Image 3: Checkerboard
    img3 = np.zeros((50, 50), dtype=np.uint8)
    for i in range(50):
        for j in range(50):
            img3[i, j] = 255 if (i // 10 + j // 10) % 2 == 0 else 0
    images.append(img3)
    names.append("checkerboard")
    
    print(f"Created {len(images)} test images")
    
    # Process all images with the same operations
    operations = [
        ("negative", lambda img: ImageProcessor.apply_negative(img)),
        ("brightness+30", lambda img: ImageProcessor.adjust_brightness(img, 30)),
        ("gamma_1.5", lambda img: ImageProcessor.apply_gamma_correction(img, 1.5)),
        ("downscale_2", lambda img: ImageProcessor.downscale_bilinear(img, 2))
    ]
    
    for op_name, operation in operations:
        print(f"\nApplying {op_name} to all images...")
        for i, (img, name) in enumerate(zip(images, names)):
            result = operation(img)
            print(f"   {name}: {img.shape} -> {result.shape}")
    
    print("\nBatch processing completed!")


def example_custom_pipeline():
    """Example of creating a custom processing pipeline."""
    print("\n\nExample: Custom Processing Pipeline")
    print("-" * 50)
    
    # Create a test image
    test_img = np.random.randint(0, 256, (80, 80), dtype=np.uint8)
    print(f"Starting with image: {test_img.shape}")
    
    # Define a custom pipeline
    pipeline_steps = [
        ("Original", lambda img: img),
        ("Negative", lambda img: ImageProcessor.apply_negative(img)),
        ("Brightness +20", lambda img: ImageProcessor.adjust_brightness(img, 20)),
        ("Gamma 0.8", lambda img: ImageProcessor.apply_gamma_correction(img, 0.8)),
        ("Downscale 2x", lambda img: ImageProcessor.downscale_bilinear(img, 2)),
        ("Upscale 2x", lambda img: ImageProcessor.upscale_bilinear(img, 2))
    ]
    
    current_img = test_img
    print("\nPipeline steps:")
    
    for step_name, step_func in pipeline_steps:
        current_img = step_func(current_img)
        print(f"   {step_name}: {current_img.shape}, range [{current_img.min()}, {current_img.max()}]")
    
    print("\nPipeline completed!")


def main():
    """Run all examples."""
    print("=" * 60)
    print("ImageProcessor Class - Usage Examples")
    print("=" * 60)
    
    try:
        example_individual_operations()
        example_batch_processing()
        example_custom_pipeline()
        
        print("\n" + "=" * 60)
        print("All examples completed successfully!")
        print("=" * 60)
        
    except Exception as e:
        print(f"Example failed with error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
