#!/usr/bin/env python3
"""
Demonstration script for the ImageRepair system.
Shows how to use the repair system programmatically without command line arguments.
"""

import numpy as np
from pathlib import Path
from image_processor import ImageProcessor
from image_repair import ImageRepair


def create_damaged_test_image():
    """Create a synthetic test image with various quality issues."""
    print("Creating test image with quality issues...")
    
    # Create base image (gradient with some patterns)
    h, w = 200, 200
    img = np.zeros((h, w), dtype=np.uint8)
    
    # Add gradient background
    for i in range(h):
        for j in range(w):
            img[i, j] = int((i + j) / 2)
    
    # Add some patterns
    img[50:70, 50:70] = 200  # Bright square
    img[120:140, 120:140] = 30  # Dark square
    
    # Add noise
    noise = np.random.normal(0, 20, (h, w))
    img = np.clip(img + noise, 0, 255).astype(np.uint8)
    
    # Make it darker overall
    img = np.clip(img * 0.6, 0, 255).astype(np.uint8)
    
    # Add some blur effect
    blurred = np.zeros_like(img, dtype=np.float32)
    for i in range(1, h-1):
        for j in range(1, w-1):
            blurred[i, j] = np.mean(img[i-1:i+2, j-1:j+2])
    
    img = np.clip(blurred * 0.7 + img * 0.3, 0, 255).astype(np.uint8)
    
    print(f"Test image created: {img.shape}, range [{img.min()}, {img.max()}]")
    return img


def demonstrate_repair_system():
    """Demonstrate the image repair system with a test image."""
    print("=" * 60)
    print("Image Repair System Demonstration")
    print("=" * 60)
    
    # Create a damaged test image
    damaged_img = create_damaged_test_image()
    
    # Save the damaged image
    output_dir = Path("./repair_demo_outputs")
    output_dir.mkdir(exist_ok=True)
    
    damaged_path = output_dir / "damaged_test_image.png"
    ImageProcessor.save_image_with_title(damaged_img, "Damaged Test Image", damaged_path)
    print(f"Damaged test image saved to: {damaged_path}")
    
    # Initialize repair system
    repair_system = ImageRepair()
    
    # Analyze the damaged image
    print("\n" + "-" * 40)
    analysis = repair_system.analyze_image(damaged_img)
    
    # Demonstrate different repair levels
    repair_levels = ['conservative', 'auto', 'aggressive']
    
    for level in repair_levels:
        print(f"\n" + "=" * 40)
        print(f"Applying {level.upper()} repair...")
        print("=" * 40)
        
        # Repair image
        repaired_img = repair_system.repair_image(damaged_img, analysis, level)
        
        # Save repaired image
        repaired_path = output_dir / f"repaired_{level}.png"
        ImageProcessor.save_image_with_title(repaired_img, f"Repaired Image ({level})", repaired_path)
        
        # Generate comparison and report
        repair_system.save_repair_report(damaged_img, repaired_img, analysis, repaired_path)
        
        print(f"Repaired image saved to: {repaired_path}")
        
        # Show some statistics
        print(f"Original range: [{damaged_img.min()}, {damaged_img.max()}]")
        print(f"Repaired range: [{repaired_img.min()}, {repaired_img.max()}]")
        print(f"Original std dev: {np.std(damaged_img):.2f}")
        print(f"Repaired std dev: {np.std(repaired_img):.2f}")
    
    print(f"\nAll repaired images saved to: {output_dir}")
    return output_dir


def demonstrate_custom_repair():
    """Demonstrate custom repair pipeline."""
    print("\n" + "=" * 60)
    print("Custom Repair Pipeline Demonstration")
    print("=" * 60)
    
    # Create test image
    test_img = np.random.randint(0, 256, (150, 150), dtype=np.uint8)
    
    # Add some specific issues
    test_img[50:100, 50:100] = 20  # Dark region
    test_img[0:50, 0:50] = 240     # Bright region
    
    # Add noise
    noise = np.random.normal(0, 15, test_img.shape)
    test_img = np.clip(test_img + noise, 0, 255).astype(np.uint8)
    
    print(f"Custom test image created: {test_img.shape}")
    
    # Save original
    output_dir = Path("./repair_demo_outputs")
    original_path = output_dir / "custom_test_original.png"
    ImageProcessor.save_image_with_title(test_img, "Custom Test Original", original_path)
    
    # Initialize repair system
    repair_system = ImageRepair()
    
    # Analyze
    analysis = repair_system.analyze_image(test_img)
    
    # Apply custom repair sequence
    print("\nApplying custom repair sequence...")
    
    # Step 1: Noise reduction
    print("  Step 1: Noise reduction...")
    step1 = repair_system._reduce_noise(test_img, 1.2)
    
    # Step 2: Brightness correction
    print("  Step 2: Brightness correction...")
    step2 = repair_system._correct_brightness(step1, 1.0)
    
    # Step 3: Contrast enhancement
    print("  Step 3: Contrast enhancement...")
    step3 = repair_system._enhance_contrast(step2, 1.0)
    
    # Step 4: Edge enhancement
    print("  Step 4: Edge enhancement...")
    final = repair_system._enhance_edges(step3, 0.8)
    
    # Save result
    custom_repaired_path = output_dir / "custom_repaired.png"
    ImageProcessor.save_image_with_title(final, "Custom Repaired Image", custom_repaired_path)
    
    # Generate comparison
    repair_system.save_repair_report(test_img, final, analysis, custom_repaired_path)
    
    print(f"Custom repaired image saved to: {custom_repaired_path}")
    
    return custom_repaired_path


def demonstrate_batch_repair():
    """Demonstrate batch repair of multiple images."""
    print("\n" + "=" * 60)
    print("Batch Repair Demonstration")
    print("=" * 60)
    
    # Create multiple test images with different issues
    images = []
    names = []
    
    # Image 1: Dark and noisy
    img1 = np.random.randint(0, 100, (100, 100), dtype=np.uint8)
    noise1 = np.random.normal(0, 25, img1.shape)
    img1 = np.clip(img1 + noise1, 0, 255).astype(np.uint8)
    images.append(img1)
    names.append("dark_noisy")
    
    # Image 2: Bright and low contrast
    img2 = np.random.randint(150, 256, (100, 100), dtype=np.uint8)
    img2 = np.clip(img2 * 0.8, 0, 255).astype(np.uint8)
    images.append(img2)
    names.append("bright_low_contrast")
    
    # Image 3: Blurry
    img3 = np.random.randint(0, 256, (100, 100), dtype=np.uint8)
    blurred = np.zeros_like(img3, dtype=np.float32)
    for i in range(1, 99):
        for j in range(1, 99):
            blurred[i, j] = np.mean(img3[i-1:i+2, j-1:j+2])
    img3 = np.clip(blurred * 0.8 + img3 * 0.2, 0, 255).astype(np.uint8)
    images.append(img3)
    names.append("blurry")
    
    print(f"Created {len(images)} test images with different issues")
    
    # Initialize repair system
    repair_system = ImageRepair()
    
    # Process all images
    output_dir = Path("./repair_demo_outputs")
    batch_results = []
    
    for i, (img, name) in enumerate(zip(images, names)):
        print(f"\nProcessing {name}...")
        
        # Save original
        orig_path = output_dir / f"batch_{name}_original.png"
        ImageProcessor.save_image_with_title(img, f"Original {name}", orig_path)
        
        # Analyze and repair
        analysis = repair_system.analyze_image(img)
        repaired = repair_system.repair_image(img, analysis, 'auto')
        
        # Save repaired
        repaired_path = output_dir / f"batch_{name}_repaired.png"
        ImageProcessor.save_image_with_title(repaired, f"Repaired {name}", repaired_path)
        
        # Generate report
        repair_system.save_repair_report(img, repaired, analysis, repaired_path)
        
        batch_results.append({
            'name': name,
            'original': orig_path,
            'repaired': repaired_path,
            'analysis': analysis
        })
        
        print(f"  {name}: {img.shape} -> {repaired.shape}")
        print(f"  Quality improved from {analysis['overall_score']:.2f} to {np.mean([analysis['brightness_score'], analysis['contrast_score'], analysis['noise_score'], analysis['blur_score']]):.2f}")
    
    print(f"\nBatch processing complete. All results saved to: {output_dir}")
    return batch_results


def main():
    """Run all demonstrations."""
    print("Image Repair System - Complete Demonstration")
    print("=" * 60)
    
    try:
        # Basic repair demonstration
        output_dir = demonstrate_repair_system()
        
        # Custom repair pipeline
        custom_result = demonstrate_custom_repair()
        
        # Batch repair
        batch_results = demonstrate_batch_repair()
        
        print("\n" + "=" * 60)
        print("All demonstrations completed successfully!")
        print(f"Output directory: {output_dir}")
        print("=" * 60)
        
        # Summary
        print("\nGenerated files:")
        for file_path in output_dir.glob("*.png"):
            print(f"  - {file_path.name}")
        for file_path in output_dir.glob("*.txt"):
            print(f"  - {file_path.name}")
        
    except Exception as e:
        print(f"Demonstration failed with error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
