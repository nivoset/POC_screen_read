"""Example script showing how to use the text extractor."""
from screen_capture import ScreenCapture
from text_extractor import TextExtractor
import time


def main():
    """Example: Extract text from the screen."""
    # Initialize screen capture
    print("Capturing screen...")
    screen_capture = ScreenCapture()
    image = screen_capture.capture_screen()
    
    # Initialize text extractor
    print("Initializing OCR...")
    extractor = TextExtractor(languages=['en'], gpu=False)
    
    # Extract all text
    print("Extracting text from screen...")
    start_time = time.time()
    all_text = extractor.extract_text_simple(image)
    elapsed = time.time() - start_time
    
    print(f"\nExtracted text ({elapsed:.2f}s):")
    print("=" * 80)
    print(all_text)
    print("=" * 80)
    
    # Extract links/URLs
    print("\nExtracting links...")
    links = extractor.extract_links(image)
    if links:
        print("Found links:")
        for link in links:
            print(f"  - {link}")
    else:
        print("No links found.")
    
    # Extract with details (bounding boxes)
    print("\nExtracting text with details...")
    detailed_results = extractor.extract_text_with_details(image)
    print(f"Found {len(detailed_results)} text regions:")
    for i, result in enumerate(detailed_results[:5], 1):  # Show first 5
        print(f"  {i}. '{result['text']}' (confidence: {result['confidence']:.2f})")


if __name__ == "__main__":
    main()

