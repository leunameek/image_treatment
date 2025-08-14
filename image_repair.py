#!/usr/bin/env python3
"""
Image Repair System
Automatically analyzes and repairs damaged images using various image processing techniques.
No user interface required - all processing is done programmatically.
"""

import argparse
import numpy as np
from pathlib import Path
from image_processor import ImageProcessor


class ImageRepair:
    """
    Automated image repair system that analyzes image quality and applies
    appropriate repair techniques based on detected issues.
    """
    
    def __init__(self):
        self.repair_methods = {
            'noise_reduction': self._reduce_noise,
            'contrast_enhancement': self._enhance_contrast,
            'brightness_correction': self._correct_brightness,
            'gamma_correction': self._correct_gamma,
            'histogram_equalization': self._equalize_histogram,
            'edge_enhancement': self._enhance_edges,
            'blur_reduction': self._reduce_blur
        }
    
    def analyze_image(self, img):
        """
        Analyze image quality and detect potential issues.
        
        Args:
            img (np.ndarray): Input image
            
        Returns:
            dict: Analysis results with detected issues and scores
        """
        print("Analyzing image quality...")
        
        analysis = {
            'dimensions': img.shape,
            'brightness_score': 0.0,
            'contrast_score': 0.0,
            'noise_score': 0.0,
            'blur_score': 0.0,
            'issues': [],
            'recommendations': []
        }
        
        # Analyze brightness
        mean_brightness = np.mean(img)
        if mean_brightness < 50:
            analysis['brightness_score'] = 0.2
            analysis['issues'].append('Image is too dark')
            analysis['recommendations'].append('brightness_correction')
        elif mean_brightness > 200:
            analysis['brightness_score'] = 0.3
            analysis['issues'].append('Image is too bright')
            analysis['recommendations'].append('brightness_correction')
        else:
            analysis['brightness_score'] = 0.8
        
        # Analyze contrast
        std_dev = np.std(img)
        if std_dev < 30:
            analysis['contrast_score'] = 0.2
            analysis['issues'].append('Low contrast')
            analysis['recommendations'].extend(['contrast_enhancement', 'histogram_equalization'])
        elif std_dev > 80:
            analysis['contrast_score'] = 0.6
            analysis['issues'].append('High contrast (may be over-processed)')
        else:
            analysis['contrast_score'] = 0.9
        
        # Analyze noise (using local variance)
        h, w = img.shape
        local_vars = []
        for i in range(0, h-8, 8):
            for j in range(0, w-8, 8):
                patch = img[i:i+8, j:j+8]
                local_vars.append(np.var(patch))
        
        avg_local_var = np.mean(local_vars)
        if avg_local_var > 1000:
            analysis['noise_score'] = 0.2
            analysis['issues'].append('High noise detected')
            analysis['recommendations'].append('noise_reduction')
        else:
            analysis['noise_score'] = 0.8
        
        # Analyze blur (using Laplacian variance)
        laplacian_var = self._compute_laplacian_variance(img)
        if laplacian_var < 100:
            analysis['blur_score'] = 0.3
            analysis['issues'].append('Image appears blurry')
            analysis['recommendations'].append('edge_enhancement')
        else:
            analysis['blur_score'] = 0.8
        
        # Overall quality score
        scores = [analysis['brightness_score'], analysis['contrast_score'], 
                 analysis['noise_score'], analysis['blur_score']]
        analysis['overall_score'] = np.mean(scores)
        
        print(f"Analysis complete. Overall quality score: {analysis['overall_score']:.2f}")
        if analysis['issues']:
            print("Detected issues:")
            for issue in analysis['issues']:
                print(f"  - {issue}")
        
        return analysis
    
    def _compute_laplacian_variance(self, img):
        """Compute Laplacian variance as a measure of image sharpness."""
        # Simple Laplacian kernel
        kernel = np.array([[0, -1, 0], [-1, 4, -1], [0, -1, 0]])
        
        # Apply convolution manually
        h, w = img.shape
        result = np.zeros((h-2, w-2))
        
        for i in range(1, h-1):
            for j in range(1, w-1):
                patch = img[i-1:i+2, j-1:j+2]
                result[i-1, j-1] = np.sum(patch * kernel)
        
        return np.var(result)
    
    def repair_image(self, img, analysis, repair_level='auto'):
        """
        Apply repair techniques based on analysis results.
        
        Args:
            img (np.ndarray): Input image
            analysis (dict): Analysis results
            repair_level (str): 'auto', 'conservative', or 'aggressive'
            
        Returns:
            np.ndarray: Repaired image
        """
        print("Applying repair techniques...")
        
        repaired_img = img.copy()
        applied_repairs = []
        
        # Determine repair intensity based on level
        if repair_level == 'conservative':
            intensity_multiplier = 0.5
        elif repair_level == 'aggressive':
            intensity_multiplier = 1.5
        else:  # auto
            intensity_multiplier = 1.0
        
        # Apply recommended repairs
        for repair_type in analysis['recommendations']:
            if repair_type in self.repair_methods:
                try:
                    repaired_img = self.repair_methods[repair_type](repaired_img, intensity_multiplier)
                    applied_repairs.append(repair_type)
                    print(f"  Applied: {repair_type}")
                except Exception as e:
                    print(f"  Failed to apply {repair_type}: {e}")
        
        # Apply general improvements if no specific repairs were applied
        if not applied_repairs:
            print("  Applying general improvements...")
            repaired_img = self._apply_general_improvements(repaired_img, intensity_multiplier)
        
        print(f"Repair complete. Applied {len(applied_repairs)} techniques.")
        return repaired_img
    
    def _reduce_noise(self, img, intensity=1.0):
        """Reduce image noise using bilateral filtering approach."""
        # Simple noise reduction using local averaging with edge preservation
        h, w = img.shape
        result = np.zeros_like(img, dtype=np.float32)
        
        window_size = max(3, int(3 * intensity))
        sigma = 10.0 * intensity
        
        for i in range(window_size//2, h - window_size//2):
            for j in range(window_size//2, w - window_size//2):
                window = img[i-window_size//2:i+window_size//2+1, 
                           j-window_size//2:j+window_size//2+1]
                center_val = img[i, j]
                
                # Weighted average based on intensity difference
                weights = np.exp(-((window - center_val) ** 2) / (2 * sigma ** 2))
                weights = weights / np.sum(weights)
                
                result[i, j] = np.sum(window * weights)
        
        return ImageProcessor.clip_u8(result)
    
    def _enhance_contrast(self, img, intensity=1.0):
        """Enhance image contrast using histogram stretching."""
        # Adaptive contrast enhancement
        p_low = 2.0 * intensity
        p_high = 98.0 - 2.0 * intensity
        
        low_percentile = np.percentile(img, p_low)
        high_percentile = np.percentile(img, p_high)
        
        if high_percentile > low_percentile:
            enhanced = ((img.astype(np.float32) - low_percentile) / 
                       (high_percentile - low_percentile)) * 255
            return ImageProcessor.clip_u8(enhanced)
        return img
    
    def _correct_brightness(self, img, intensity=1.0):
        """Correct image brightness."""
        mean_brightness = np.mean(img)
        target_brightness = 128
        
        if mean_brightness < 50:  # Too dark
            delta = int((target_brightness - mean_brightness) * 0.3 * intensity)
            return ImageProcessor.adjust_brightness(img, delta)
        elif mean_brightness > 200:  # Too bright
            delta = int((target_brightness - mean_brightness) * 0.3 * intensity)
            return ImageProcessor.adjust_brightness(img, delta)
        
        return img
    
    def _correct_gamma(self, img, intensity=1.0):
        """Apply gamma correction for better brightness distribution."""
        mean_brightness = np.mean(img)
        
        if mean_brightness < 80:  # Dark image
            gamma = 1.0 + 0.5 * intensity
            return ImageProcessor.apply_gamma_correction(img, gamma)
        elif mean_brightness > 180:  # Bright image
            gamma = 1.0 - 0.3 * intensity
            return ImageProcessor.apply_gamma_correction(img, gamma)
        
        return img
    
    def _equalize_histogram(self, img, intensity=1.0):
        """Apply histogram equalization for better contrast."""
        # Adaptive histogram equalization
        h, w = img.shape
        result = np.zeros_like(img, dtype=np.float32)
        
        # Compute cumulative histogram
        hist = ImageProcessor.histogram(img)
        cdf = np.cumsum(hist)
        cdf_normalized = cdf / cdf[-1]
        
        # Apply equalization
        for i in range(h):
            for j in range(w):
                pixel_val = img[i, j]
                result[i, j] = cdf_normalized[pixel_val] * 255
        
        # Blend with original based on intensity
        alpha = 0.3 * intensity
        blended = alpha * result + (1 - alpha) * img.astype(np.float32)
        
        return ImageProcessor.clip_u8(blended)
    
    def _enhance_edges(self, img, intensity=1.0):
        """Enhance image edges for sharper appearance."""
        # Simple edge enhancement using unsharp masking
        h, w = img.shape
        
        # Create blurred version
        blurred = np.zeros_like(img, dtype=np.float32)
        kernel_size = max(3, int(5 * intensity))
        
        for i in range(kernel_size//2, h - kernel_size//2):
            for j in range(kernel_size//2, w - kernel_size//2):
                window = img[i-kernel_size//2:i+kernel_size//2+1, 
                           j-kernel_size//2:j+kernel_size//2+1]
                blurred[i, j] = np.mean(window)
        
        # Unsharp masking
        sharpened = img.astype(np.float32) + 0.5 * intensity * (img.astype(np.float32) - blurred)
        
        return ImageProcessor.clip_u8(sharpened)
    
    def _reduce_blur(self, img, intensity=1.0):
        """Reduce blur using edge enhancement."""
        return self._enhance_edges(img, intensity)
    
    def _apply_general_improvements(self, img, intensity=1.0):
        """Apply general improvements when no specific issues are detected."""
        # Mild contrast enhancement
        enhanced = self._enhance_contrast(img, intensity * 0.5)
        
        # Slight sharpening
        sharpened = self._enhance_edges(enhanced, intensity * 0.3)
        
        return sharpened
    
    def save_repair_report(self, original_img, repaired_img, analysis, output_path):
        """Save a visual comparison and repair report."""
        # Create comparison image
        h, w = original_img.shape
        
        # Create banner
        banner_h = 40
        banner = np.full((banner_h, w*2, 3), 255, dtype=np.uint8)
        
        # Add text to banner
        import cv2
        cv2.putText(banner, "Original", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 
                   0.7, (0,0,0), 2, cv2.LINE_AA)
        cv2.putText(banner, "Repaired", (w+10, 25), cv2.FONT_HERSHEY_SIMPLEX, 
                   0.7, (0,0,0), 2, cv2.LINE_AA)
        
        # Convert images to BGR for display
        if original_img.ndim == 2:
            orig_bgr = cv2.cvtColor(original_img, cv2.COLOR_GRAY2BGR)
            rep_bgr = cv2.cvtColor(repaired_img, cv2.COLOR_GRAY2BGR)
        else:
            orig_bgr = original_img
            rep_bgr = repaired_img
        
        # Concatenate images horizontally
        comparison = np.hstack([orig_bgr, rep_bgr])
        
        # Add banner
        final_image = np.vstack([banner, comparison])
        
        # Save comparison
        comparison_path = output_path.parent / f"{output_path.stem}_comparison.png"
        cv2.imwrite(str(comparison_path), final_image)
        
        # Save repair report
        report_path = output_path.parent / f"{output_path.stem}_report.txt"
        with open(report_path, 'w') as f:
            f.write("Image Repair Report\n")
            f.write("=" * 50 + "\n\n")
            f.write(f"Original dimensions: {analysis['dimensions']}\n")
            f.write(f"Overall quality score: {analysis['overall_score']:.2f}/1.0\n\n")
            
            f.write("Quality Analysis:\n")
            f.write(f"  Brightness score: {analysis['brightness_score']:.2f}/1.0\n")
            f.write(f"  Contrast score: {analysis['contrast_score']:.2f}/1.0\n")
            f.write(f"  Noise score: {analysis['noise_score']:.2f}/1.0\n")
            f.write(f"  Sharpness score: {analysis['blur_score']:.2f}/1.0\n\n")
            
            if analysis['issues']:
                f.write("Detected Issues:\n")
                for issue in analysis['issues']:
                    f.write(f"  - {issue}\n")
                f.write("\n")
            
            if analysis['recommendations']:
                f.write("Applied Repairs:\n")
                for repair in analysis['recommendations']:
                    f.write(f"  - {repair}\n")
                f.write("\n")
            
            f.write("Files generated:\n")
            f.write(f"  - Repaired image: {output_path.name}\n")
            f.write(f"  - Comparison: {comparison_path.name}\n")
            f.write(f"  - This report: {report_path.name}\n")
        
        print(f"Repair report saved to: {report_path}")
        print(f"Comparison image saved to: {comparison_path}")


def main():
    """Main function for image repair."""
    parser = argparse.ArgumentParser(description="Automated Image Repair System")
    parser.add_argument("input_image", help="Path to input image")
    parser.add_argument("--output", "-o", default="./repaired_image.png", 
                       help="Output path for repaired image")
    parser.add_argument("--repair-level", "-l", choices=['conservative', 'auto', 'aggressive'],
                       default='auto', help="Repair intensity level")
    parser.add_argument("--no-report", action='store_true', 
                       help="Skip generating repair report")
    
    args = parser.parse_args()
    
    # Validate input file
    input_path = Path(args.input_image)
    if not input_path.exists():
        print(f"Error: Input file '{input_path}' not found.")
        return
    
    # Create output directory
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    print("=" * 60)
    print("Automated Image Repair System")
    print("=" * 60)
    print(f"Input image: {input_path}")
    print(f"Output path: {output_path}")
    print(f"Repair level: {args.repair_level}")
    print()
    
    try:
        # Load image
        print("Loading image...")
        img = ImageProcessor.imread_gray(str(input_path))
        print(f"Image loaded: {img.shape}, range [{img.min()}, {img.max()}]")
        
        # Initialize repair system
        repair_system = ImageRepair()
        
        # Analyze image
        analysis = repair_system.analyze_image(img)
        
        # Repair image
        repaired_img = repair_system.repair_image(img, analysis, args.repair_level)
        
        # Save repaired image
        print(f"Saving repaired image to: {output_path}")
        ImageProcessor.save_image_with_title(repaired_img, "Repaired Image", output_path)
        
        # Generate report (unless disabled)
        if not args.no_report:
            repair_system.save_repair_report(img, repaired_img, analysis, output_path)
        
        print("\n" + "=" * 60)
        print("Image repair completed successfully!")
        print(f"Repaired image saved to: {output_path}")
        print("=" * 60)
        
    except Exception as e:
        print(f"Error during image repair: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
