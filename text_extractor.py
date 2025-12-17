"""Text extraction module using EasyOCR for OCR."""
import easyocr
import numpy as np
from typing import List, Tuple, Dict, Optional
from PIL import Image
from gpu_utils import is_cuda_available


class TextExtractor:
    """Handles text extraction from images using EasyOCR."""
    
    def __init__(self, languages: List[str] = ['en'], gpu: bool = None):
        """
        Initialize the text extractor.
        
        Args:
            languages: List of language codes (e.g., ['en', 'es'])
            gpu: Whether to use GPU acceleration. If None, auto-detects CUDA availability.
        """
        # Auto-detect GPU if not specified
        if gpu is None:
            gpu = is_cuda_available()
        
        self.gpu = gpu
        if gpu:
            print(f"Initializing EasyOCR reader with GPU (languages: {languages})...")
        else:
            print(f"Initializing EasyOCR reader with CPU (languages: {languages})...")
        
        self.reader = easyocr.Reader(languages, gpu=gpu)
        
        if gpu:
            print("EasyOCR reader initialized with GPU acceleration.")
        else:
            print("EasyOCR reader initialized (CPU mode).")
    
    def extract_text(self, image: np.ndarray, detail: int = 0) -> List[str]:
        """
        Extract all text from an image.
        
        Args:
            image: Input image as numpy array (H, W, 3) in RGB format
            detail: 0 for simple text list, 1 for detailed results with coordinates
        
        Returns:
            If detail=0: List of extracted text strings
            If detail=1: List of tuples (bbox, text, confidence)
        """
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

