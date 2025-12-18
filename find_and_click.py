"""Find and click on elements containing specific text."""
import pyautogui
import numpy as np
from screen_capture import ScreenCapture
from detector import YOLODetector
from text_extractor import TextExtractor
from ollama_extractor import OllamaExtractor
from gpu_utils import print_gpu_info
import cv2
from typing import Optional, Tuple


class ElementFinder:
    """Finds and clicks on UI elements containing specific text."""
    
    def __init__(self, model_path: str = "desktop.pt", use_ocr: bool = True, use_ollama: bool = True):
        """
        Initialize the element finder.
        
        Args:
            model_path: Path to YOLO model file
            use_ocr: Whether to use EasyOCR for text extraction
            use_ollama: Whether to use Ollama as fallback for text extraction
        """
        print("Initializing Element Finder...")
        print_gpu_info()
        print()
        
        # Initialize screen capture
        print("Initializing screen capture...")
        self.screen_capture = ScreenCapture()
        screen_size = self.screen_capture.get_screen_size()
        print(f"Screen size: {screen_size[0]}x{screen_size[1]}")
        
        # Initialize YOLO detector
        print("Loading YOLO model...")
        self.detector = YOLODetector(model_path)
        class_names = self.detector.get_class_names()
        print(f"Model loaded. Classes: {len(class_names)}")
        
        # Initialize text extractors
        self.text_extractor = None
        self.ollama_extractor = None
        
        if use_ocr:
            try:
                print("Initializing text extractor...")
                from text_extractor import TextExtractor
                self.text_extractor = TextExtractor(languages=['en'], gpu=None)
                print("Text extractor initialized.")
            except Exception as e:
                print(f"Warning: Could not initialize text extractor: {e}")
        
        if use_ollama:
            try:
                print("Checking Ollama availability...")
                from ollama_extractor import OllamaExtractor
                # Try vision models in order of preference
                ollama_models = ["qwen3-vl:latest", "llava:13b", "llava"]
                for model_name in ollama_models:
                    test_extractor = OllamaExtractor(model=model_name)
                    if test_extractor.is_available():
                        self.ollama_extractor = test_extractor
                        print(f"Ollama extractor initialized with model: {model_name}")
                        break
                if self.ollama_extractor is None:
                    print("Warning: No available Ollama vision models found.")
            except Exception as e:
                print(f"Warning: Could not initialize Ollama extractor: {e}")
        
        if not self.text_extractor and not self.ollama_extractor:
            print("Warning: No text extraction available. Text search will not work.")
        
        print("\nElement Finder initialized successfully.")
    
    def find_element_with_text(self, search_text: str, case_sensitive: bool = False) -> Optional[Tuple[int, int, int, int]]:
        """
        Find an element containing the specified text.
        
        Args:
            search_text: Text to search for
            case_sensitive: Whether search should be case sensitive
        
        Returns:
            Optional[Tuple[int, int, int, int]]: Bounding box (x1, y1, x2, y2) if found, None otherwise
        """
        print(f"\nSearching for element containing text: '{search_text}'")
        
        # Capture screen
        print("Capturing screen...")
        color_frame = self.screen_capture.capture_screen()
        
        # Convert to grayscale for detection
        gray_frame = cv2.cvtColor(color_frame, cv2.COLOR_RGB2GRAY)
        gray_frame_3ch = cv2.cvtColor(gray_frame, cv2.COLOR_GRAY2RGB)
        
        # Run YOLO detection
        print("Running YOLO detection...")
        detections = self.detector.detect(gray_frame_3ch, color_image=color_frame)
        print(f"Found {len(detections)} detections")
        
        # Search through detections for text
        search_text_lower = search_text.lower() if not case_sensitive else search_text
        
        # Phase 1: Try OCR on all detections first
        print("\n=== Phase 1: OCR on all detections ===")
        ocr_results = []  # Store OCR results for each detection
        
        for i, det in enumerate(detections):
            x1, y1, x2, y2 = det['box']
            print(f"\nOCR on detection {i+1}/{len(detections)}: {det['class']} (confidence: {det['confidence']:.2f})")
            
            extracted_text = None
            
            # Try EasyOCR
            if self.text_extractor:
                try:
                    extracted_text = self.text_extractor.extract_from_region(color_frame, x1, y1, x2, y2)
                    extracted_text = extracted_text.strip()
                    if extracted_text:
                        print(f"  OCR text: '{extracted_text}'")
                    else:
                        print(f"  OCR: No text found")
                except Exception as e:
                    print(f"  OCR error: {e}")
            
            # Store result (text or None)
            ocr_results.append({
                'detection': det,
                'text': extracted_text,
                'box': (x1, y1, x2, y2)
            })
            
            # Check if this OCR result matches
            if extracted_text:
                text_to_check = extracted_text.lower() if not case_sensitive else extracted_text
                if search_text_lower in text_to_check:
                    print(f"  ✓ Found match with OCR! Text: '{extracted_text}'")
                    return (x1, y1, x2, y2)
        
        # Phase 2: If not found, try LLM on unrecognizable ones first
        if self.ollama_extractor:
            print("\n=== Phase 2: LLM on unrecognizable detections ===")
            unrecognizable = [r for r in ocr_results if not r['text'] or not r['text'].strip()]
            
            for i, result in enumerate(unrecognizable):
                det = result['detection']
                x1, y1, x2, y2 = result['box']
                print(f"\nLLM on unrecognizable {i+1}/{len(unrecognizable)}: {det['class']} (confidence: {det['confidence']:.2f})")
                
                try:
                    extracted_text = self.ollama_extractor.extract_from_region(color_frame, x1, y1, x2, y2)
                    extracted_text = extracted_text.strip()
                    if extracted_text:
                        print(f"  LLM text: '{extracted_text}'")
                        
                        # Check if matches
                        text_to_check = extracted_text.lower() if not case_sensitive else extracted_text
                        if search_text_lower in text_to_check:
                            print(f"  ✓ Found match with LLM! Text: '{extracted_text}'")
                            return (x1, y1, x2, y2)
                    else:
                        print(f"  LLM: No text found")
                except Exception as e:
                    print(f"  LLM error: {e}")
            
            # Phase 3: If still not found, try LLM on recognized ones too (to verify/improve)
            print("\n=== Phase 3: LLM on recognized detections (verification) ===")
            recognizable = [r for r in ocr_results if r['text'] and r['text'].strip()]
            
            for i, result in enumerate(recognizable):
                det = result['detection']
                x1, y1, x2, y2 = result['box']
                ocr_text = result['text']
                print(f"\nLLM verification {i+1}/{len(recognizable)}: {det['class']} (OCR: '{ocr_text}')")
                
                try:
                    extracted_text = self.ollama_extractor.extract_from_region(color_frame, x1, y1, x2, y2)
                    extracted_text = extracted_text.strip()
                    if extracted_text:
                        print(f"  LLM text: '{extracted_text}'")
                        
                        # Check if matches (might have better extraction than OCR)
                        text_to_check = extracted_text.lower() if not case_sensitive else extracted_text
                        if search_text_lower in text_to_check:
                            print(f"  ✓ Found match with LLM verification! Text: '{extracted_text}'")
                            return (x1, y1, x2, y2)
                    else:
                        print(f"  LLM: No text found")
                except Exception as e:
                    print(f"  LLM error: {e}")
        
        print(f"\nNo element found containing text: '{search_text}'")
        return None
    
    def click_element(self, box: Tuple[int, int, int, int], button: str = 'left') -> bool:
        """
        Click on the center of a bounding box.
        
        Args:
            box: Bounding box (x1, y1, x2, y2)
            button: Mouse button to click ('left', 'right', 'middle')
        
        Returns:
            bool: True if click was successful
        """
        x1, y1, x2, y2 = box
        
        # Calculate center
        center_x = (x1 + x2) // 2
        center_y = (y1 + y2) // 2
        
        print(f"Clicking at center: ({center_x}, {center_y})")
        
        try:
            pyautogui.click(center_x, center_y, button=button)
            print(f"Successfully clicked {button} button at ({center_x}, {center_y})")
            return True
        except Exception as e:
            print(f"Error clicking: {e}")
            return False
    
    def find_and_click(self, search_text: str, case_sensitive: bool = False, button: str = 'left') -> bool:
        """
        Find an element containing text and click on it.
        
        Args:
            search_text: Text to search for
            case_sensitive: Whether search should be case sensitive
            button: Mouse button to click ('left', 'right', 'middle')
        
        Returns:
            bool: True if element was found and clicked
        """
        box = self.find_element_with_text(search_text, case_sensitive)
        
        if box:
            return self.click_element(box, button)
        else:
            return False


def main():
    """Main function to find and click on 'poolside' element."""
    try:
        # Initialize finder
        finder = ElementFinder()
        
        # Find and click on element containing "poolside"
        success = finder.find_and_click("Momma Beth", case_sensitive=False, button='left')
        
        if success:
            print("\n✓ Successfully found and clicked on 'poolside' element")
        else:
            print("\n✗ Failed to find or click on 'poolside' element")
        
        return success
        
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    main()

