"""Screen capture module for capturing desktop screenshots."""
import pyautogui
import numpy as np
from PIL import Image
from typing import Tuple


class ScreenCapture:
    """Handles screen capture using PyAutoGUI."""
    
    def __init__(self):
        """Initialize the screen capture module."""
        self.screen_size = pyautogui.size()
    
    def capture_screen(self) -> np.ndarray:
        """
        Capture the full desktop screen.
        
        Returns:
            numpy.ndarray: Screenshot as RGB array (H, W, 3)
        """
        screenshot = pyautogui.screenshot()
        # Convert PIL Image to numpy array
        img_array = np.array(screenshot)
        # Ensure RGB format (not RGBA)
        if img_array.shape[2] == 4:
            img_array = img_array[:, :, :3]
        return img_array
    
    def get_screen_size(self) -> Tuple[int, int]:
        """
        Get the current screen size.
        
        Returns:
            Tuple[int, int]: (width, height) of the screen
        """
        return self.screen_size
    
    def capture_as_pil(self) -> Image.Image:
        """
        Capture the screen as a PIL Image.
        
        Returns:
            PIL.Image: Screenshot as PIL Image
        """
        return pyautogui.screenshot()

