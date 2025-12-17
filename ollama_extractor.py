"""Ollama vision model integration for text extraction."""
import ollama
import numpy as np
from typing import Optional
from io import BytesIO
from PIL import Image


class OllamaExtractor:
    """Handles text extraction using Ollama vision models."""
    
    def __init__(self, model: str = "llava", host: str = None):
        """
        Initialize the Ollama extractor.
        
        Args:
            model: Name of the Ollama vision model (e.g., "llava", "llama3.2-vision", "qwen3-vl")
            host: Optional host URL for Ollama (defaults to localhost:11434)
        """
        self.model = model
        # Set custom host if provided
        if host:
            ollama.Client(host=host)
    
    def _image_to_bytes(self, image: np.ndarray) -> bytes:
        """
        Convert numpy array image to bytes.
        
        Args:
            image: Image as numpy array (H, W, 3) in RGB format
            
        Returns:
            bytes: Image as PNG bytes
        """
        # Convert numpy array to PIL Image
        pil_image = Image.fromarray(image.astype('uint8'), 'RGB')
        
        # Convert to bytes
        buffered = BytesIO()
        pil_image.save(buffered, format="PNG")
        return buffered.getvalue()
    
    def extract_text(self, image: np.ndarray, prompt: Optional[str] = None) -> str:
        """
        Extract text from an image using Ollama vision model.
        
        Args:
            image: Input image as numpy array (H, W, 3) in RGB format
            prompt: Optional custom prompt. Default asks for significant text.
            
        Returns:
            str: Extracted text or description
        """
        if prompt is None:
            prompt = (
                "Look at this image and extract all significant text, words, labels, "
                "or readable content. Focus on text that would be important for understanding "
                "what this image represents. If there are URLs, links, or important identifiers, "
                "make sure to also include icons with likely meanings with anything that is important."
                "include them. Return only the text content, nothing else."
            )
        
        try:
            # Convert image to bytes
            image_bytes = self._image_to_bytes(image)
            
            # Use ollama chat API with image
            response = ollama.chat(
                model=self.model,
                messages=[{
                    'role': 'user',
                    'content': prompt,
                    'images': [image_bytes]
                }],
                stream=False
            )
            print("response", response.message)
            
            extracted_text = response.message.content.strip()
            return extracted_text
            
        except Exception as e:
            print(f"Error in Ollama extraction: {e}")
            return ""
    
    def extract_from_region(self, image: np.ndarray, x1: int, y1: int, x2: int, y2: int, 
                            prompt: Optional[str] = None) -> str:
        """
        Extract text from a specific region of an image.
        
        Args:
            image: Full image as numpy array
            x1, y1: Top-left corner coordinates
            x2, y2: Bottom-right corner coordinates
            prompt: Optional custom prompt
            
        Returns:
            str: Extracted text from the region
        """
        # Crop the region
        region = image[y1:y2, x1:x2]
        
        # Extract text
        return self.extract_text(region, prompt)
    
    def is_available(self) -> bool:
        """
        Check if Ollama is available and the model exists.
        
        Returns:
            bool: True if Ollama is available and model exists
        """
        try:
            # List available models
            models_list = ollama.list()
            
            # ollama.list() returns an object with .models attribute
            # Each model has .model attribute with the name
            if hasattr(models_list, 'models'):
                model_names = [model.model for model in models_list.models]
            else:
                # Fallback if structure is different
                return False
            
            # Check if our model is in the list (exact match or prefix match)
            # Handle cases like "llava" matching "llava:13b" or "qwen3-vl:latest"
            for name in model_names:
                # Exact match
                if self.model == name:
                    return True
                # Model name with tag (e.g., "llava:13b")
                if name.startswith(self.model + ':'):
                    return True
                # Model name without tag matches our model with tag
                if ':' in self.model:
                    base_name = self.model.split(':')[0]
                    if name == base_name or name.startswith(base_name + ':'):
                        return True
            
            return False
            
        except Exception as e:
            print(f"Error checking Ollama availability: {e}")
            return False

