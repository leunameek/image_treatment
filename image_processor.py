import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


class ImageProcessor:
    """
    A class containing various image processing algorithms implemented from scratch.
    All algorithms are designed for educational purposes without using built-in functions.
    """
    
    @staticmethod
    def imread_gray(path):
        """
        Load and convert image to grayscale with normalization.
        
        Args:
            path (str): Path to the input image
            
        Returns:
            np.ndarray: Grayscale image as uint8 array
            
        Raises:
            FileNotFoundError: If image cannot be loaded
        """
        img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if img is None:
            raise FileNotFoundError(f"No se puede cargar la imagen: {path}")
        
        if len(img.shape) == 3:
            R = img[:, :, 2].astype(np.float32)
            G = img[:, :, 1].astype(np.float32)
            B = img[:, :, 0].astype(np.float32)
            gray = 0.2989 * R + 0.5870 * G + 0.1140 * B
        else:
            gray = img.astype(np.float32)
        
        gmin, gmax = gray.min(), gray.max()
        if gmax > gmin:
            norm = (gray - gmin) * (255.0 / (gmax - gmin))
        else:
            norm = np.zeros_like(gray, dtype=np.float32)
        
        gray = np.clip(norm, 0, 255).astype(np.uint8)
        return gray
    
    @staticmethod
    def clip_u8(x):
        """Clip values to [0, 255] range and convert to uint8."""
        return np.clip(x, 0, 255).astype(np.uint8)
    
    @staticmethod
    def histogram(img):
        """
        Compute histogram of image without using built-in functions.
        
        Args:
            img (np.ndarray): Input image
            
        Returns:
            np.ndarray: Histogram counts for values 0-255
        """
        img_u8 = img.astype(np.uint8)
        counts = np.bincount(img_u8.flatten(), minlength=256)
        return counts
    
    @staticmethod
    def save_image_with_title(img, title, out_path):
        """
        Save image with a title banner at the top.
        
        Args:
            img (np.ndarray): Image to save
            title (str): Title text to display
            out_path (Path): Output file path
        """
        h, w = img.shape[:2]
        
        # Dynamic banner height based on image width
        banner_h = max(30, min(80, int(w * 0.05)))
        
        # Dynamic font scale based on image width
        font_scale = max(0.3, min(1.5, w / 1000.0))
        
        # Dynamic thickness based on font scale
        thickness = max(1, int(font_scale * 2))
        
        # Convert grayscale to BGR for display
        if img.ndim == 2:
            vis = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        else:
            vis = img.copy()
        
        # Create white banner
        banner = np.full((banner_h, w, 3), 255, dtype=np.uint8)
        vis = np.vstack([banner, vis])
        
        # Center text on banner
        text_size = cv2.getTextSize(title, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)[0]
        text_x = max(8, (w - text_size[0]) // 2)
        text_y = banner_h - max(8, (banner_h - text_size[1]) // 2)
        
        cv2.putText(vis, title, (text_x, text_y), cv2.FONT_HERSHEY_SIMPLEX, 
                   font_scale, (0,0,0), thickness, cv2.LINE_AA)
        cv2.imwrite(str(out_path), vis)
    
    @staticmethod
    def save_histogram_plot(img, title, out_path):
        """
        Save histogram plot of the image.
        
        Args:
            img (np.ndarray): Input image
            title (str): Plot title
            out_path (Path): Output file path
        """
        counts = ImageProcessor.histogram(img)
        plt.figure(figsize=(6,4))
        plt.bar(np.arange(256), counts, width=1.0)
        plt.title(title)
        plt.xlabel("Nivel de gris")
        plt.ylabel("Frecuencia de pixeles")
        plt.xlim(0,255)
        plt.tight_layout()
        plt.savefig(out_path, dpi=150)
        plt.close()
    
    @staticmethod
    def pair_save(img, header_title, base_name, out_dir):
        """
        Save both image and histogram with consistent naming.
        
        Args:
            img (np.ndarray): Image to save
            header_title (str): Title for the image
            base_name (str): Base name for output files
            out_dir (Path): Output directory
            
        Returns:
            tuple: Paths to saved image and histogram files
        """
        ih, iw = img.shape[:2]
        title = f"{header_title} | Dim: {iw}x{ih}"
        img_path = out_dir / f"{base_name}.png"
        hist_path = out_dir / f"{base_name}_hist.png"
        
        ImageProcessor.save_image_with_title(img, title, img_path)
        ImageProcessor.save_histogram_plot(img, f"Histograma: {header_title}", hist_path)
        
        return img_path, hist_path
    
    @staticmethod
    def rotate_image(img, angle_deg):
        """
        Rotate image using affine transformation with bilinear interpolation.
        
        Args:
            img (np.ndarray): Input image
            angle_deg (float): Rotation angle in degrees
            
        Returns:
            np.ndarray: Rotated image
        """
        h, w = img.shape[:2]
        
        angle_rad = np.radians(angle_deg)
        cos_angle = np.cos(angle_rad)
        sin_angle = np.sin(angle_rad)
        
        # Calculate new dimensions to accommodate rotated image
        cos_abs = abs(cos_angle)
        sin_abs = abs(sin_angle)
        new_w = int(h * sin_abs + w * cos_abs)
        new_h = int(h * cos_abs + w * sin_abs)
        
        result = np.zeros((new_h, new_w), dtype=np.float32)
        
        # Calculate centers
        center_x = w / 2.0
        center_y = h / 2.0
        new_center_x = new_w / 2.0
        new_center_y = new_h / 2.0
        
        # Apply rotation with bilinear interpolation
        for i in range(new_h):
            for j in range(new_w):
                # Transform coordinates
                x = j - new_center_x
                y = i - new_center_y
                
                src_x = x * cos_angle + y * sin_angle
                src_y = -x * sin_angle + y * cos_angle
                
                src_x += center_x
                src_y += center_y
                
                # Bilinear interpolation
                if 0 <= src_x < w - 1 and 0 <= src_y < h - 1:
                    x1, y1 = int(src_x), int(src_y)
                    x2, y2 = x1 + 1, y1 + 1
                    
                    wx = src_x - x1
                    wy = src_y - y1
                    
                    p11 = img[y1, x1].astype(np.float32)
                    p12 = img[y1, x2].astype(np.float32)
                    p21 = img[y2, x1].astype(np.float32)
                    p22 = img[y2, x2].astype(np.float32)
                    
                    result[i, j] = (1 - wx) * (1 - wy) * p11 + \
                                  (1 - wx) * wy * p12 + \
                                  wx * (1 - wy) * p21 + \
                                  wx * wy * p22
                else:
                    result[i, j] = 0
        
        return ImageProcessor.clip_u8(result)
    
    @staticmethod
    def downscale(img, k):
        """
        Downscale image using nearest neighbor interpolation.
        
        Args:
            img (np.ndarray): Input image
            k (int): Downscaling factor
            
        Returns:
            np.ndarray: Downscaled image
        """
        h, w = img.shape[:2]
        new_h, new_w = max(1, h // k), max(1, w // k)
        
        result = np.zeros((new_h, new_w), dtype=img.dtype)
        
        for i in range(new_h):
            for j in range(new_w):
                src_i = i * k
                src_j = j * k
                
                src_i = min(src_i, h - 1)
                src_j = min(src_j, w - 1)
                
                result[i, j] = img[src_i, src_j]
        
        return result
    
    @staticmethod
    def upscale(img, k):
        """
        Upscale image using nearest neighbor interpolation.
        
        Args:
            img (np.ndarray): Input image
            k (int): Upscaling factor
            
        Returns:
            np.ndarray: Upscaled image
        """
        h, w = img.shape[:2]
        new_h, new_w = h * k, w * k
        
        result = np.zeros((new_h, new_w), dtype=img.dtype)
        
        for i in range(new_h):
            for j in range(new_w):
                src_i = i // k
                src_j = j // k
                
                src_i = min(src_i, h - 1)
                src_j = min(src_j, w - 1)
                
                result[i, j] = img[src_i, src_j]
        
        return result
    
    @staticmethod
    def downscale_bilinear(img, k):
        """
        Downscale image using bilinear interpolation.
        
        Args:
            img (np.ndarray): Input image
            k (int): Downscaling factor
            
        Returns:
            np.ndarray: Downscaled image
        """
        h, w = img.shape[:2]
        new_h, new_w = max(1, h // k), max(1, w // k)
        
        result = np.zeros((new_h, new_w), dtype=np.float32)
        
        for i in range(new_h):
            for j in range(new_w):
                src_i = (i + 0.5) * k
                src_j = (j + 0.5) * k
                
                i1, j1 = int(src_i), int(src_j)
                i2, j2 = min(i1 + 1, h - 1), min(j1 + 1, w - 1)
                
                wi = src_i - i1
                wj = src_j - j1
                
                p11 = img[i1, j1].astype(np.float32)
                p12 = img[i1, j2].astype(np.float32)
                p21 = img[i2, j1].astype(np.float32)
                p22 = img[i2, j2].astype(np.float32)
                
                result[i, j] = (1 - wi) * (1 - wj) * p11 + \
                              (1 - wi) * wj * p12 + \
                              wi * (1 - wj) * p21 + \
                              wi * wj * p22
        
        return ImageProcessor.clip_u8(result)
    
    @staticmethod
    def upscale_bilinear(img, k):
        """
        Upscale image using bilinear interpolation.
        
        Args:
            img (np.ndarray): Input image
            k (int): Upscaling factor
            
        Returns:
            np.ndarray: Upscaled image
        """
        h, w = img.shape[:2]
        new_h, new_w = h * k, w * k
        
        result = np.zeros((new_h, new_w), dtype=np.float32)
        
        for i in range(new_h):
            for j in range(new_w):
                src_i = i / k
                src_j = j / k
                
                i1, j1 = int(src_i), int(src_j)
                i2, j2 = min(i1 + 1, h - 1), min(j1 + 1, w - 1)
                
                wi = src_i - i1
                wj = src_j - j1
                
                p11 = img[i1, j1].astype(np.float32)
                p12 = img[i1, j2].astype(np.float32)
                p21 = img[i2, j1].astype(np.float32)
                p22 = img[i2, j2].astype(np.float32)
                
                result[i, j] = (1 - wi) * (1 - wj) * p11 + \
                              (1 - wi) * wj * p12 + \
                              wi * (1 - wj) * p21 + \
                              wi * wj * p22
        
        return ImageProcessor.clip_u8(result)
    
    @staticmethod
    def apply_negative(img):
        """
        Apply negative transformation to image.
        
        Args:
            img (np.ndarray): Input image
            
        Returns:
            np.ndarray: Negated image
        """
        return ImageProcessor.clip_u8(255 - img)
    
    @staticmethod
    def adjust_brightness(img, delta):
        """
        Adjust image brightness by adding/subtracting a constant.
        
        Args:
            img (np.ndarray): Input image
            delta (int): Brightness adjustment value (positive for increase, negative for decrease)
            
        Returns:
            np.ndarray: Brightness-adjusted image
        """
        return ImageProcessor.clip_u8(img.astype(np.int16) + delta)
    
    @staticmethod
    def apply_gamma_correction(img, gamma):
        """
        Apply gamma correction to image.
        
        Args:
            img (np.ndarray): Input image
            gamma (float): Gamma value (γ > 1 darkens, γ < 1 brightens)
            
        Returns:
            np.ndarray: Gamma-corrected image
        """
        gamma_img = ((img/255.0) ** (1.0/gamma)) * 255.0
        return ImageProcessor.clip_u8(gamma_img)
    
    @staticmethod
    def apply_logarithmic_contrast(img):
        """
        Apply logarithmic contrast enhancement.
        
        Args:
            img (np.ndarray): Input image
            
        Returns:
            np.ndarray: Log-enhanced image
        """
        log_img = 255.0 * (np.log1p(img.astype(np.float64)) / np.log1p(255.0))
        return ImageProcessor.clip_u8(log_img)
    
    @staticmethod
    def apply_exponential_contrast(img, alpha):
        """
        Apply exponential contrast enhancement.
        
        Args:
            img (np.ndarray): Input image
            alpha (float): Enhancement parameter (α > 0)
            
        Returns:
            np.ndarray: Exponentially enhanced image
        """
        x = img.astype(np.float64) / 255.0
        exp_img = (np.expm1(alpha * x) / np.expm1(alpha)) * 255.0
        return ImageProcessor.clip_u8(exp_img)
    
    @staticmethod
    def normalize_to_range(img, target_min, target_max):
        """
        Normalize image to a specific range.
        
        Args:
            img (np.ndarray): Input image
            target_min (float): Target minimum value
            target_max (float): Target maximum value
            
        Returns:
            tuple: (normalized_values, normalized_visual)
        """
        gmin, gmax = img.min(), img.max()
        
        if gmax > gmin:
            normalized = ((img.astype(np.float64) - gmin) * 
                         ((target_max - target_min) / (gmax - gmin))) + target_min
        else:
            normalized = np.full_like(img, target_min, dtype=np.float64)
        
        # Create visual version for display
        if target_min < 0:  # For [-1, 1] range
            visual = ((normalized - target_min) / (target_max - target_min)) * 255.0
        else:  # For [0, 100] range
            visual = (normalized / target_max) * 255.0
        
        return normalized, ImageProcessor.clip_u8(visual)
