"""Text extraction module using EasyOCR for OCR."""
import easyocr
import numpy as np
import cv2
from typing import List, Tuple, Dict, Optional
from PIL import Image
from gpu_utils import is_cuda_available


class TextExtractor:
    """Handles text extraction from images using EasyOCR."""
    
    def __init__(self, languages: List[str] = ['en'], gpu: bool = None, 
                 enhance_contrast: bool = True, enhance_alpha: float = 1.5):
        """
        Initialize the text extractor.
        
        Args:
            languages: List of language codes (e.g., ['en', 'es'])
            gpu: Whether to use GPU acceleration. If None, auto-detects CUDA availability.
            enhance_contrast: Whether to enhance contrast before OCR
            enhance_alpha: Contrast enhancement factor (1.0 = no change, >1.0 = more contrast)
        """
        # Auto-detect GPU if not specified
        if gpu is None:
            gpu = is_cuda_available()
            if gpu:
                print("CUDA detected - EasyOCR will use GPU acceleration")
        
        self.gpu = gpu
        self.enhance_contrast = enhance_contrast
        self.enhance_alpha = enhance_alpha
        
        if gpu:
            print(f"Initializing EasyOCR reader with GPU (languages: {languages})...")
            print("Note: EasyOCR will automatically use CUDA if available")
        else:
            print(f"Initializing EasyOCR reader with CPU (languages: {languages})...")
        
        # EasyOCR automatically detects and uses CUDA if available, even if gpu=True
        # Setting gpu=True tells it to prefer GPU, but it will fall back to CPU if needed
        try:
            self.reader = easyocr.Reader(languages, gpu=gpu)
            
            # Verify GPU usage if we requested it
            if gpu:
                # Check if EasyOCR is actually using GPU by checking if CUDA is available
                # EasyOCR uses PyTorch under the hood, so we can check torch
                try:
                    import torch
                    if torch.cuda.is_available():
                        print(f"✓ EasyOCR initialized with GPU acceleration (CUDA device: {torch.cuda.get_device_name(0)})")
                    else:
                        print("⚠ EasyOCR initialized but CUDA not available - using CPU")
                        self.gpu = False
                except ImportError:
                    print("✓ EasyOCR initialized (GPU mode requested)")
            else:
                print("EasyOCR reader initialized (CPU mode).")
        except Exception as e:
            print(f"Error initializing EasyOCR: {e}")
            if gpu:
                print("Falling back to CPU mode...")
                self.gpu = False
                self.reader = easyocr.Reader(languages, gpu=False)
                print("EasyOCR reader initialized (CPU mode - fallback).")
            else:
                raise
        
        if enhance_contrast:
            print(f"Contrast enhancement enabled (alpha={enhance_alpha})")
    
    def extract_text(self, image: np.ndarray, detail: int = 0, preprocess: bool = True) -> List[str]:
        """
        Extract all text from an image.
        
        Args:
            image: Input image as numpy array (H, W, 3) in RGB format
            detail: 0 for simple text list, 1 for detailed results with coordinates
            preprocess: Whether to preprocess the image before OCR
        
        Returns:
            If detail=0: List of extracted text strings
            If detail=1: List of tuples (bbox, text, confidence)
        """
        # Preprocess image if enabled
        if preprocess and self.enhance_contrast:
            image = self._preprocess_image(image)
        
        results = self.reader.readtext(image, detail=detail)
        
        if detail == 0:
            return results
        else:
            return results
    
    def extract_text_simple(self, image: np.ndarray) -> str:
        """
        Extract all text from an image and return as a single string.
        
        Args:
            image: Input image as numpy array (H, W, 3) in RGB format
        
        Returns:
            str: All extracted text joined with newlines
        """
        texts = self.extract_text(image, detail=0)
        return '\n'.join(texts)
    
    def extract_text_with_details(self, image: np.ndarray) -> List[Dict]:
        """
        Extract text with bounding boxes and confidence scores.
        
        Args:
            image: Input image as numpy array (H, W, 3) in RGB format
        
        Returns:
            List[Dict]: List of dictionaries, each containing:
                - 'text': extracted text (str)
                - 'bbox': bounding box coordinates (list of 4 points)
                - 'confidence': confidence score (float)
        """
        results = self.reader.readtext(image, detail=1)
        
        detections = []
        for bbox, text, confidence in results:
            detections.append({
                'text': text,
                'bbox': bbox,
                'confidence': confidence
            })
        
        return detections
    
    def _preprocess_image(self, image: np.ndarray) -> np.ndarray:
        """
        Preprocess image to improve OCR accuracy.
        
        Args:
            image: Input image as numpy array (H, W, 3) in RGB format
        
        Returns:
            numpy.ndarray: Preprocessed image
        """
        processed = image.copy()
        
        if self.enhance_contrast:
            # Convert to LAB color space for better contrast enhancement
            lab = cv2.cvtColor(processed, cv2.COLOR_RGB2LAB)
            l, a, b = cv2.split(lab)
            
            # Apply CLAHE (Contrast Limited Adaptive Histogram Equalization) to L channel
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            l_enhanced = clahe.apply(l)
            
            # Merge channels and convert back to RGB
            lab_enhanced = cv2.merge([l_enhanced, a, b])
            processed = cv2.cvtColor(lab_enhanced, cv2.COLOR_LAB2RGB)
            
            # Additional contrast adjustment
            processed = cv2.convertScaleAbs(processed, alpha=self.enhance_alpha, beta=0)
        
        # Convert to grayscale for OCR (EasyOCR works better with grayscale)
        if len(processed.shape) == 3:
            processed = cv2.cvtColor(processed, cv2.COLOR_RGB2GRAY)
            # Convert back to 3-channel for EasyOCR compatibility
            processed = cv2.cvtColor(processed, cv2.COLOR_GRAY2RGB)
        
        return processed
    
    def extract_from_region(self, image: np.ndarray, x1: int, y1: int, x2: int, y2: int) -> str:
        """
        Extract text from a specific region of an image.
        
        Args:
            image: Full image as numpy array
            x1, y1: Top-left corner coordinates
            x2, y2: Bottom-right corner coordinates
        
        Returns:
            str: Extracted text from the region
        """
        # Crop the region
        region = image[y1:y2, x1:x2]
        
        # Preprocess the region to enhance contrast
        if self.enhance_contrast:
            region = self._preprocess_image(region)
        
        # Extract text
        texts = self.extract_text(region, detail=0)
        return '\n'.join(texts)
    
    def extract_links(self, image: np.ndarray) -> List[str]:
        """
        Extract potential URLs/links from an image.
        
        Args:
            image: Input image as numpy array
        
        Returns:
            List[str]: List of potential URLs/links found
        """
        import re
        
        # Extract all text
        all_text = self.extract_text_simple(image)
        
        # Find URLs using regex
        url_pattern = r'https?://[^\s]+|www\.[^\s]+|[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}[^\s]*'
        urls = re.findall(url_pattern, all_text)
        
        return urls

