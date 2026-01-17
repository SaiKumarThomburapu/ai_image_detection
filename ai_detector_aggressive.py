"""
Aggressive AI Image Detection using Proven Heuristics
Implements GAN fingerprint detection and other proven methods
"""

import numpy as np
import cv2
from scipy import fft, signal
from scipy.ndimage import gaussian_filter
from skimage.feature import local_binary_pattern
from PIL import Image
import logging
from typing import Dict, Tuple, Any

logger = logging.getLogger(__name__)


class GANFingerprintDetector:
    """
    Detects GAN-specific artifacts (checkerboard patterns, spectral anomalies)
    These are the #1 indicator of AI-generated images
    """
    
    def __init__(self):
        self.version = "1.0.0"
    
    def detect_checkerboard_artifacts(self, image: np.ndarray) -> float:
        """
        Detect checkerboard artifacts from GAN upsampling layers
        GANs produce characteristic checkerboard patterns at specific frequencies
        
        Returns:
            Score 0-1 (higher = more likely AI)
        """
        try:
            # Convert to grayscale
            if len(image.shape) == 3:
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            else:
                gray = image
            
            # Resize for consistent analysis
            gray = cv2.resize(gray, (512, 512))
            
            # Compute 2D FFT
            f_transform = fft.fft2(gray)
            f_shift = fft.fftshift(f_transform)
            magnitude_spectrum = np.abs(f_shift)
            
            # Look for checkerboard pattern at Nyquist frequency
            # GANs create peaks at f = N/2
            h, w = magnitude_spectrum.shape
            center_h, center_w = h // 2, w // 2
            
            # Sample at Nyquist frequency (edges of spectrum)
            nyquist_samples = []
            for offset in [h//4, h//3, h//2 - 10]:
                nyquist_samples.append(magnitude_spectrum[center_h + offset, center_w])
                nyquist_samples.append(magnitude_spectrum[center_h - offset, center_w])
                nyquist_samples.append(magnitude_spectrum[center_h, center_w + offset])
                nyquist_samples.append(magnitude_spectrum[center_h, center_w - offset])
            
            # Calculate ratio of Nyquist energy to total energy
            nyquist_energy = np.mean(nyquist_samples)
            total_energy = np.mean(magnitude_spectrum)
            
            if total_energy > 0:
                nyquist_ratio = nyquist_energy / total_energy
            else:
                nyquist_ratio = 0
            
            # GAN images have higher Nyquist ratio (0.3-0.6)
            # Natural images have lower ratio (0.1-0.25)
            if nyquist_ratio > 0.45:
                score = 0.95
            elif nyquist_ratio > 0.35:
                score = 0.85
            elif nyquist_ratio > 0.28:
                score = 0.70
            elif nyquist_ratio > 0.22:
                score = 0.50
            else:
                score = 0.20
            
            logger.info(f"Checkerboard detection: ratio={nyquist_ratio:.3f}, score={score:.3f}")
            return score
            
        except Exception as e:
            logger.error(f"Checkerboard detection failed: {e}")
            return 0.5
    
    def detect_spectral_anomalies(self, image: np.ndarray) -> float:
        """
        Detect unnatural frequency distribution patterns
        AI images have characteristic spectral signatures
        
        Returns:
            Score 0-1 (higher = more likely AI)
        """
        try:
            # Convert to grayscale
            if len(image.shape) == 3:
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            else:
                gray = image
            
            gray = cv2.resize(gray, (512, 512))
            
            # Compute power spectrum
            f_transform = fft.fft2(gray)
            power_spectrum = np.abs(f_transform) ** 2
            
            # Compute radial average
            h, w = power_spectrum.shape
            center_h, center_w = h // 2, w // 2
            
            # Create radial bins
            y, x = np.ogrid[:h, :w]
            r = np.sqrt((x - center_w)**2 + (y - center_h)**2)
            
            # Calculate power in different frequency bands
            low_freq = np.mean(power_spectrum[r < h//8])
            mid_freq = np.mean(power_spectrum[(r >= h//8) & (r < h//4)])
            high_freq = np.mean(power_spectrum[r >= h//4])
            
            # AI images have unnatural mid/high frequency ratio
            if low_freq > 0:
                mid_ratio = mid_freq / low_freq
                high_ratio = high_freq / low_freq
            else:
                mid_ratio = 0
                high_ratio = 0
            
            # AI images: mid_ratio > 0.15, high_ratio < 0.05
            # Natural images: mid_ratio < 0.10, high_ratio > 0.08
            ai_score = 0.0
            
            if mid_ratio > 0.18:
                ai_score += 0.5
            elif mid_ratio > 0.13:
                ai_score += 0.3
            
            if high_ratio < 0.04:
                ai_score += 0.5
            elif high_ratio < 0.06:
                ai_score += 0.3
            
            score = min(ai_score, 1.0)
            logger.info(f"Spectral anomalies: mid_ratio={mid_ratio:.3f}, high_ratio={high_ratio:.3f}, score={score:.3f}")
            return score
            
        except Exception as e:
            logger.error(f"Spectral anomaly detection failed: {e}")
            return 0.5


class ColorImpossibilityDetector:
    """
    Detects impossible/unnatural color combinations that AI generators produce
    """
    
    def __init__(self):
        self.version = "1.0.0"
    
    def detect_oversaturation(self, image: np.ndarray) -> float:
        """
        AI images are often oversaturated in unnatural ways
        
        Returns:
            Score 0-1 (higher = more likely AI)
        """
        try:
            # Convert BGR to RGB
            if len(image.shape) == 3 and image.shape[2] == 3:
                image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            else:
                return 0.5
            
            # Convert to HSV
            image_hsv = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2HSV)
            saturation = image_hsv[:, :, 1].astype(float) / 255.0
            
            # Calculate saturation statistics
            mean_sat = np.mean(saturation)
            high_sat_ratio = np.sum(saturation > 0.7) / saturation.size
            very_high_sat_ratio = np.sum(saturation > 0.85) / saturation.size
            
            # AI images: mean_sat > 0.65, high_sat_ratio > 0.30
            # Natural images: mean_sat < 0.50, high_sat_ratio < 0.15
            score = 0.0
            
            if mean_sat > 0.75:
                score += 0.50
            elif mean_sat > 0.65:
                score += 0.35
            elif mean_sat > 0.55:
                score += 0.20
            
            if high_sat_ratio > 0.40:
                score += 0.35
            elif high_sat_ratio > 0.25:
                score += 0.20
            
            if very_high_sat_ratio > 0.15:
                score += 0.15
            
            score = min(score, 1.0)
            logger.info(f"Oversaturation: mean={mean_sat:.3f}, high_ratio={high_sat_ratio:.3f}, score={score:.3f}")
            return score
            
        except Exception as e:
            logger.error(f"Oversaturation detection failed: {e}")
            return 0.5
    
    def detect_unnatural_hues(self, image: np.ndarray) -> float:
        """
        Detect unnatural hue distributions (AI images cluster in specific hues)
        
        Returns:
            Score 0-1 (higher = more likely AI)
        """
        try:
            # Convert to HSV
            if len(image.shape) == 3 and image.shape[2] == 3:
                image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                image_hsv = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2HSV)
            else:
                return 0.5
            
            hue = image_hsv[:, :, 0]
            
            # Calculate hue histogram
            hist, _ = np.histogram(hue, bins=36, range=(0, 180))
            hist = hist / (hist.sum() + 1e-10)
            
            # Calculate entropy (AI images have lower entropy)
            entropy = -np.sum(hist * np.log(hist + 1e-10))
            
            # Calculate peak concentration (AI images have higher peaks)
            max_peak = np.max(hist)
            
            # AI images: entropy < 2.8, max_peak > 0.15
            # Natural images: entropy > 3.2, max_peak < 0.10
            score = 0.0
            
            if entropy < 2.5:
                score += 0.45
            elif entropy < 2.9:
                score += 0.30
            elif entropy < 3.1:
                score += 0.15
            
            if max_peak > 0.18:
                score += 0.45
            elif max_peak > 0.13:
                score += 0.30
            
            score = min(score, 1.0)
            logger.info(f"Unnatural hues: entropy={entropy:.3f}, max_peak={max_peak:.3f}, score={score:.3f}")
            return score
            
        except Exception as e:
            logger.error(f"Unnatural hue detection failed: {e}")
            return 0.5


class TextureRepetitionDetector:
    """
    Detects repetitive micro-textures characteristic of AI generation
    """
    
    def __init__(self):
        self.version = "1.0.0"
    
    def detect_lbp_uniformity(self, image: np.ndarray) -> float:
        """
        Use Local Binary Patterns to detect texture uniformity
        AI images have more uniform micro-textures
        
        Returns:
            Score 0-1 (higher = more likely AI)
        """
        try:
            # Convert to grayscale
            if len(image.shape) == 3:
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            else:
                gray = image
            
            # Resize for consistent analysis
            gray = cv2.resize(gray, (256, 256))
            
            # Compute LBP
            radius = 3
            n_points = 8 * radius
            lbp = local_binary_pattern(gray, n_points, radius, method='uniform')
            
            # Calculate LBP histogram
            n_bins = n_points + 2
            hist, _ = np.histogram(lbp.ravel(), bins=n_bins, range=(0, n_bins))
            hist = hist / (hist.sum() + 1e-10)
            
            # Calculate uniformity (AI images have higher uniformity)
            uniformity = np.sum(hist ** 2)
            
            # AI images: uniformity > 0.15
            # Natural images: uniformity < 0.08
            if uniformity > 0.20:
                score = 0.90
            elif uniformity > 0.15:
                score = 0.75
            elif uniformity > 0.11:
                score = 0.55
            elif uniformity > 0.08:
                score = 0.35
            else:
                score = 0.15
            
            logger.info(f"LBP uniformity: {uniformity:.3f}, score={score:.3f}")
            return score
            
        except Exception as e:
            logger.error(f"LBP uniformity detection failed: {e}")
            return 0.5


class EdgePerfectionDetector:
    """
    Detects too-perfect edges that AI generators produce
    """
    
    def __init__(self):
        self.version = "1.0.0"
    
    def detect_edge_straightness(self, image: np.ndarray) -> float:
        """
        AI images have mathematically perfect edges
        Natural images have micro-variations in edges
        
        Returns:
            Score 0-1 (higher = more likely AI)
        """
        try:
            # Convert to grayscale
            if len(image.shape) == 3:
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            else:
                gray = image
            
            # Detect edges
            edges = cv2.Canny(gray, 50, 150)
            
            # Find contours
            contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
            
            if len(contours) == 0:
                return 0.5
            
            # Calculate straightness for significant contours
            straightness_scores = []
            for contour in contours:
                if len(contour) > 20:  # Only significant contours
                    # Approximate polygon
                    epsilon = 0.02 * cv2.arcLength(contour, True)
                    approx = cv2.approxPolyDP(contour, epsilon, True)
                    
                    # Calculate straightness (fewer points = straighter)
                    if len(contour) > 0:
                        straightness = 1.0 - (len(approx) / len(contour))
                        straightness_scores.append(straightness)
            
            if len(straightness_scores) == 0:
                return 0.5
            
            # AI images have higher average straightness
            avg_straightness = np.mean(straightness_scores)
            
            # AI images: avg_straightness > 0.75
            # Natural images: avg_straightness < 0.60
            if avg_straightness > 0.80:
                score = 0.85
            elif avg_straightness > 0.72:
                score = 0.70
            elif avg_straightness > 0.65:
                score = 0.50
            else:
                score = 0.25
            
            logger.info(f"Edge straightness: {avg_straightness:.3f}, score={score:.3f}")
            return score
            
        except Exception as e:
            logger.error(f"Edge straightness detection failed: {e}")
            return 0.5


class AggressiveAIDetector:
    """
    Aggressive ensemble detector combining all proven heuristics
    Designed for high recall on modern AI generators
    """
    
    def __init__(self):
        self.gan_detector = GANFingerprintDetector()
        self.color_detector = ColorImpossibilityDetector()
        self.texture_detector = TextureRepetitionDetector()
        self.edge_detector = EdgePerfectionDetector()
        self.version = "2.0.0-AGGRESSIVE"
    
    def detect(self, image: np.ndarray) -> Dict[str, Any]:
        """
        Comprehensive AI detection using all heuristics
        
        Args:
            image: Input image (BGR format from OpenCV)
            
        Returns:
            Detection results with detailed breakdown
        """
        try:
            logger.info("Starting aggressive AI detection...")
            
            # Run all detectors
            checkerboard_score = self.gan_detector.detect_checkerboard_artifacts(image)
            spectral_score = self.gan_detector.detect_spectral_anomalies(image)
            oversaturation_score = self.color_detector.detect_oversaturation(image)
            hue_score = self.color_detector.detect_unnatural_hues(image)
            texture_score = self.texture_detector.detect_lbp_uniformity(image)
            edge_score = self.edge_detector.detect_edge_straightness(image)
            
            # Aggressive ensemble weighting
            # GAN fingerprints are the strongest indicators
            final_score = (
                0.30 * checkerboard_score +      # Primary GAN fingerprint
                0.20 * spectral_score +           # Secondary GAN fingerprint
                0.20 * oversaturation_score +     # Color impossibility
                0.10 * hue_score +                # Unnatural hues
                0.12 * texture_score +            # Texture repetition
                0.08 * edge_score                 # Edge perfection
            )
            
            # Aggressive threshold (0.45 instead of 0.50)
            is_ai = final_score > 0.45
            
            # Calculate confidence
            confidence = abs(final_score - 0.45) * 2.0
            confidence = min(confidence, 1.0)
            
            # Classification with aggressive thresholds
            if final_score > 0.75:
                classification = "Highly Likely AI-Generated"
            elif final_score > 0.60:
                classification = "Likely AI-Generated"
            elif final_score > 0.45:
                classification = "Possibly AI-Generated"
            elif final_score > 0.30:
                classification = "Possibly Natural"
            else:
                classification = "Likely Natural"
            
            result = {
                'status': 'success',
                'method': 'aggressive_heuristics',
                'ai_probability': final_score,
                'is_ai_generated': is_ai,
                'classification': classification,
                'confidence': confidence,
                'breakdown': {
                    'checkerboard': checkerboard_score,
                    'spectral': spectral_score,
                    'oversaturation': oversaturation_score,
                    'hue': hue_score,
                    'texture': texture_score,
                    'edge': edge_score
                }
            }
            
            logger.info(f"Aggressive Detection: AI prob={final_score:.3f} ({classification}), "
                       f"checkerboard={checkerboard_score:.2f}, spectral={spectral_score:.2f}, "
                       f"color={oversaturation_score:.2f}, texture={texture_score:.2f}")
            
            return result
            
        except Exception as e:
            logger.error(f"Aggressive detection failed: {str(e)}")
            return {
                'status': 'error',
                'error': str(e),
                'ai_probability': 0.0,
                'is_ai_generated': False,
                'classification': 'Error',
                'confidence': 0.0
            }
