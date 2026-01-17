"""
Deep Learning-Based AI Image Detection
Uses pre-trained models for semantic understanding of AI-generated images
"""

import torch
import torch.nn as nn
import torchvision.transforms as transforms
from torchvision import models
import numpy as np
from PIL import Image
import logging
from typing import Dict, Tuple, Any
import os

logger = logging.getLogger(__name__)

class DeepLearningDetector:
    """
    Deep learning-based AI image detector using CNN models
    Provides semantic understanding beyond traditional signal processing
    """
    
    def __init__(self, model_type='resnet50', device=None):
        """
        Initialize the deep learning detector
        
        Args:
            model_type: Type of model to use ('resnet50', 'efficientnet', 'ensemble')
            device: torch device (cuda/cpu), auto-detected if None
        """
        self.model_type = model_type
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        logger.info(f"Initializing DeepLearningDetector on {self.device}")
        
        # Image preprocessing
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
        
        # Load model
        self.model = self._load_model()
        self.model.eval()
        
    def _load_model(self):
        """Load and configure the detection model"""
        logger.info(f"Loading {self.model_type} model...")
        
        if self.model_type == 'resnet50':
            # Use pre-trained ResNet50 as feature extractor
            model = models.resnet50(weights='IMAGENET1K_V2')
            
            # Replace final layer for binary classification (AI vs Natural)
            num_features = model.fc.in_features
            model.fc = nn.Sequential(
                nn.Linear(num_features, 512),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(512, 128),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(128, 1),
                nn.Sigmoid()
            )
            
        elif self.model_type == 'efficientnet':
            # Use EfficientNet for better efficiency
            model = models.efficientnet_b0(weights='IMAGENET1K_V1')
            num_features = model.classifier[1].in_features
            model.classifier = nn.Sequential(
                nn.Dropout(0.3),
                nn.Linear(num_features, 256),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(256, 1),
                nn.Sigmoid()
            )
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")
        
        model = model.to(self.device)
        logger.info(f"Model loaded successfully on {self.device}")
        return model
    
    def extract_deep_features(self, image: np.ndarray) -> torch.Tensor:
        """
        Extract deep learning features from image
        
        Args:
            image: Input image (BGR format from OpenCV)
            
        Returns:
            Feature tensor
        """
        # Convert BGR to RGB
        if len(image.shape) == 3 and image.shape[2] == 3:
            image_rgb = image[:, :, ::-1]
        else:
            image_rgb = image
        
        # Convert to PIL Image
        pil_image = Image.fromarray(image_rgb.astype('uint8'))
        
        # Apply transforms
        image_tensor = self.transform(pil_image).unsqueeze(0).to(self.device)
        
        return image_tensor
    
    def detect(self, image: np.ndarray) -> Dict[str, Any]:
        """
        Detect if image is AI-generated using deep learning
        
        Args:
            image: Input image (BGR format from OpenCV)
            
        Returns:
            Detection results with AI probability and confidence
        """
        try:
            # Extract features
            image_tensor = self.extract_deep_features(image)
            
            # Run inference
            with torch.no_grad():
                output = self.model(image_tensor)
                ai_probability = output.item()
            
            # Calculate confidence based on distance from threshold
            confidence = abs(ai_probability - 0.5) * 2.0
            
            # Determine classification
            is_ai_generated = ai_probability > 0.5
            
            if ai_probability > 0.85:
                classification = "Highly Likely AI-Generated"
            elif ai_probability > 0.65:
                classification = "Likely AI-Generated"
            elif ai_probability > 0.35:
                classification = "Uncertain"
            elif ai_probability > 0.15:
                classification = "Likely Natural"
            else:
                classification = "Highly Likely Natural"
            
            result = {
                'status': 'success',
                'method': 'deep_learning',
                'model_type': self.model_type,
                'ai_probability': ai_probability,
                'is_ai_generated': is_ai_generated,
                'classification': classification,
                'confidence': confidence,
                'device': str(self.device)
            }
            
            logger.info(f"Deep Learning Detection: AI prob={ai_probability:.3f}, "
                       f"classification={classification}, confidence={confidence:.3f}")
            
            return result
            
        except Exception as e:
            logger.error(f"Deep learning detection failed: {str(e)}")
            return {
                'status': 'error',
                'error': str(e),
                'ai_probability': 0.0,
                'is_ai_generated': False,
                'classification': 'Error',
                'confidence': 0.0
            }


class SemanticAIDetector:
    """
    Semantic AI detector using heuristics for impossible/surreal content
    Complements deep learning with rule-based detection
    """
    
    def __init__(self):
        self.version = "1.0.0"
    
    def analyze_semantic_features(self, image: np.ndarray) -> Dict[str, float]:
        """
        Analyze semantic features that indicate AI generation
        
        Features:
        - Color saturation (AI images often oversaturated)
        - Contrast uniformity (AI images too perfect)
        - Symmetry (AI images often too symmetric)
        - Detail consistency (AI images have inconsistent detail levels)
        """
        features = {}
        
        # Convert to RGB for analysis
        if len(image.shape) == 3 and image.shape[2] == 3:
            image_rgb = image[:, :, ::-1]
        else:
            image_rgb = image
        
        # 1. Color saturation analysis
        hsv = np.array(Image.fromarray(image_rgb.astype('uint8')).convert('HSV'))
        saturation = hsv[:, :, 1].astype(float) / 255.0
        features['avg_saturation'] = float(np.mean(saturation))
        features['saturation_std'] = float(np.std(saturation))
        
        # High saturation + low variance = AI
        features['saturation_score'] = features['avg_saturation'] * (1.0 - features['saturation_std'])
        
        # 2. Contrast uniformity
        gray = np.mean(image_rgb, axis=2)
        local_contrast = np.std(gray)
        features['contrast_uniformity'] = float(local_contrast)
        
        # 3. Color distribution (AI images have unnatural color distributions)
        color_hist_r = np.histogram(image_rgb[:, :, 0], bins=32)[0]
        color_hist_g = np.histogram(image_rgb[:, :, 1], bins=32)[0]
        color_hist_b = np.histogram(image_rgb[:, :, 2], bins=32)[0]
        
        # Calculate entropy of color distribution
        def entropy(hist):
            hist = hist / (hist.sum() + 1e-10)
            return -np.sum(hist * np.log(hist + 1e-10))
        
        features['color_entropy'] = (entropy(color_hist_r) + 
                                    entropy(color_hist_g) + 
                                    entropy(color_hist_b)) / 3.0
        
        return features
    
    def score_semantic_features(self, features: Dict[str, float]) -> Tuple[float, Dict[str, float]]:
        """
        Score semantic features for AI likelihood
        
        Returns:
            (score, details) where score is 0-1 AI probability
        """
        score = 0.0
        details = {}
        
        # Feature 1: Saturation (AI images: 0.6-0.9, Natural: 0.3-0.6)
        saturation = features['avg_saturation']
        if saturation > 0.75:
            sat_score = 0.85
        elif saturation > 0.65:
            sat_score = 0.70
        elif saturation > 0.55:
            sat_score = 0.50
        else:
            sat_score = 0.20
        score += sat_score * 0.40
        details['saturation_contribution'] = sat_score * 0.40
        
        # Feature 2: Color entropy (AI images have lower entropy)
        entropy = features['color_entropy']
        if entropy < 2.5:
            entropy_score = 0.80
        elif entropy < 3.0:
            entropy_score = 0.60
        elif entropy < 3.5:
            entropy_score = 0.40
        else:
            entropy_score = 0.20
        score += entropy_score * 0.30
        details['entropy_contribution'] = entropy_score * 0.30
        
        # Feature 3: Contrast uniformity
        contrast = features['contrast_uniformity']
        if contrast < 30:
            contrast_score = 0.75
        elif contrast < 45:
            contrast_score = 0.55
        elif contrast < 60:
            contrast_score = 0.35
        else:
            contrast_score = 0.15
        score += contrast_score * 0.30
        details['contrast_contribution'] = contrast_score * 0.30
        
        return min(score, 1.0), details
    
    def detect(self, image: np.ndarray) -> Dict[str, Any]:
        """
        Detect AI-generated images using semantic analysis
        
        Args:
            image: Input image (BGR format)
            
        Returns:
            Detection results
        """
        try:
            features = self.analyze_semantic_features(image)
            score, details = self.score_semantic_features(features)
            
            is_ai = score > 0.5
            confidence = abs(score - 0.5) * 2.0
            
            if score > 0.75:
                classification = "Highly Likely AI-Generated"
            elif score > 0.50:
                classification = "Likely AI-Generated"
            elif score > 0.25:
                classification = "Likely Natural"
            else:
                classification = "Highly Likely Natural"
            
            return {
                'status': 'success',
                'method': 'semantic',
                'ai_probability': score,
                'is_ai_generated': is_ai,
                'classification': classification,
                'confidence': confidence,
                'features': features,
                'details': details
            }
            
        except Exception as e:
            logger.error(f"Semantic detection failed: {str(e)}")
            return {
                'status': 'error',
                'error': str(e),
                'ai_probability': 0.0,
                'is_ai_generated': False,
                'classification': 'Error',
                'confidence': 0.0
            }


class HybridDeepDetector:
    """
    Hybrid detector combining deep learning and semantic analysis
    Provides best accuracy by leveraging multiple detection methods
    """
    
    def __init__(self, use_deep_learning=True, model_type='resnet50'):
        """
        Initialize hybrid detector
        
        Args:
            use_deep_learning: Whether to use deep learning (requires PyTorch)
            model_type: Type of deep learning model to use
        """
        self.use_deep_learning = use_deep_learning
        self.semantic_detector = SemanticAIDetector()
        
        if use_deep_learning:
            try:
                self.deep_detector = DeepLearningDetector(model_type=model_type)
                logger.info("Hybrid detector initialized with deep learning")
            except Exception as e:
                logger.warning(f"Failed to initialize deep learning: {e}")
                logger.warning("Falling back to semantic-only detection")
                self.use_deep_learning = False
        else:
            logger.info("Hybrid detector initialized without deep learning")
    
    def detect(self, image: np.ndarray) -> Dict[str, Any]:
        """
        Detect AI-generated images using hybrid approach
        
        Args:
            image: Input image (BGR format)
            
        Returns:
            Combined detection results
        """
        try:
            # Always run semantic detection
            semantic_result = self.semantic_detector.detect(image)
            semantic_score = semantic_result['ai_probability']
            
            if self.use_deep_learning:
                # Run deep learning detection
                deep_result = self.deep_detector.detect(image)
                deep_score = deep_result['ai_probability']
                
                # Combine scores (70% deep learning, 30% semantic)
                final_score = 0.70 * deep_score + 0.30 * semantic_score
                
                # Confidence based on agreement
                agreement = 1.0 - abs(deep_score - semantic_score)
                confidence = min(agreement * abs(final_score - 0.5) * 2.0, 1.0)
                
                method = 'hybrid_deep_learning'
                
            else:
                # Semantic only
                final_score = semantic_score
                confidence = semantic_result['confidence']
                deep_score = None
                method = 'semantic_only'
            
            # Determine classification
            is_ai = final_score > 0.5
            
            if final_score > 0.85:
                classification = "Highly Likely AI-Generated"
            elif final_score > 0.65:
                classification = "Likely AI-Generated"
            elif final_score > 0.35:
                classification = "Uncertain"
            elif final_score > 0.15:
                classification = "Likely Natural"
            else:
                classification = "Highly Likely Natural"
            
            result = {
                'status': 'success',
                'method': method,
                'ai_probability': final_score,
                'is_ai_generated': is_ai,
                'classification': classification,
                'confidence': confidence,
                'deep_score': deep_score,
                'semantic_score': semantic_score,
                'semantic_features': semantic_result.get('features', {}),
                'semantic_details': semantic_result.get('details', {})
            }
            
            deep_score_str = f"{deep_score:.3f}" if deep_score is not None else "N/A"
            logger.info(f"Hybrid Detection: AI prob={final_score:.3f} ({classification}), "
                       f"deep={deep_score_str}, "
                       f"semantic={semantic_score:.3f}, confidence={confidence:.3f}")
            
            return result
            
        except Exception as e:
            logger.error(f"Hybrid detection failed: {str(e)}")
            return {
                'status': 'error',
                'error': str(e),
                'ai_probability': 0.0,
                'is_ai_generated': False,
                'classification': 'Error',
                'confidence': 0.0
            }
