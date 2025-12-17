"""Main entry point for the YOLO Desktop Preview application."""
import sys
from PyQt6.QtWidgets import QApplication
from screen_capture import ScreenCapture
from detector import YOLODetector
from preview_window import PreviewWindow
from gpu_utils import print_gpu_info

# Optional: Import text extractor if available
try:
    from text_extractor import TextExtractor
    TEXT_EXTRACTION_AVAILABLE = True
except ImportError:
    TEXT_EXTRACTION_AVAILABLE = False
    print("Text extraction not available. Install easyocr to enable OCR features.")

# Optional: Import Ollama extractor if available
try:
    from ollama_extractor import OllamaExtractor
    import ollama
    OLLAMA_AVAILABLE = True
except ImportError:
    OLLAMA_AVAILABLE = False
    print("Ollama extractor not available. Install ollama package to enable Ollama features.")


def main():
    """Main function to run the application."""
    # Create Qt application
    app = QApplication(sys.argv)
    
    try:
        # Check GPU availability
        print("Checking GPU/CUDA availability...")
        print_gpu_info()
        print()
        
        # Initialize screen capture
        print("Initializing screen capture...")
        screen_capture = ScreenCapture()
        screen_size = screen_capture.get_screen_size()
        print(f"Screen size: {screen_size[0]}x{screen_size[1]}")
        
        # Initialize YOLO detector (will auto-detect and use GPU if available)
        print("Loading YOLO model...")
        detector = YOLODetector("desktop.pt")
        class_names = detector.get_class_names()
        print(f"Model loaded. Classes: {len(class_names)}")
        print(f"Class names: {list(class_names.values())}")
        
        # Initialize text extractor if available (will auto-detect and use GPU if available)
        text_extractor = None
        if TEXT_EXTRACTION_AVAILABLE:
            try:
                print("Initializing text extractor...")
                text_extractor = TextExtractor(languages=['en'], gpu=None)  # None = auto-detect
            except Exception as e:
                print(f"Warning: Could not initialize text extractor: {e}")
                print("Continuing without text extraction...")
        
        # Initialize Ollama extractor if available
        # Try vision models in order of preference
        ollama_models = ["qwen3-vl:latest", "llava:13b", "llava"]
        ollama_extractor = None
        if OLLAMA_AVAILABLE:
            try:
                print("Checking Ollama availability...")
                # Try to find an available vision model
                for model_name in ollama_models:
                    print(f"  Trying model: {model_name}")
                    test_extractor = OllamaExtractor(model=model_name)
                    if test_extractor.is_available():
                        ollama_extractor = test_extractor
                        print(f"Ollama extractor initialized with model: {model_name}")
                        print("Will use as fallback if OCR finds no text.")
                        break
                    else:
                        print(f"  Model {model_name} not available")
                
                if ollama_extractor is None:
                    print("Warning: No available Ollama vision models found.")
                    print("Continuing without Ollama fallback...")
            except Exception as e:
                print(f"Warning: Could not initialize Ollama extractor: {e}")
                print("Continuing without Ollama fallback...")
        
        # Create and show preview window
        print("Creating preview window...")
        preview_window = PreviewWindow(
            screen_capture, 
            detector, 
            text_extractor=text_extractor,
            ollama_extractor=ollama_extractor,
            fps=15
        )
        preview_window.start()
        
        if text_extractor or ollama_extractor:
            print("Hover over detection boxes to see extracted text.")
        
        print("Application started. Close the window to exit.")
        
        # Run the application
        sys.exit(app.exec())
        
    except FileNotFoundError as e:
        print(f"Error: {e}")
        print("Make sure desktop.pt is in the current directory.")
        sys.exit(1)
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()

