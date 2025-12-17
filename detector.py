"""YOLO detection module for object detection."""
from ultralytics import YOLO
import numpy as np
from typing import List, Tuple, Dict, Optional
from pathlib import Path
from gpu_utils import get_device, get_cuda_info
from detection_utils import merge_connected_detections


class YOLODetector:
    """Handles YOLO object detection using the desktop.pt model."""
    
    def __init__(self, model_path: str = "desktop.pt", device: str = None):
        """
        Initialize the YOLO detector.
        
        Args:
            model_path: Path to the YOLO model file
            device: Device to use ('cuda', 'cpu', or None for auto-detect)
        """
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model file not found: {model_path}")
        
        # Auto-detect device if not specified
        if device is None:
            device = get_device()
        
        self.device = device
        cuda_info = get_cuda_info()
        if device == 'cuda' and cuda_info.get('available', False):
            print(f"Loading YOLO model on GPU: {cuda_info.get('device_name', 'CUDA')}")
        else:
            print(f"Loading YOLO model on CPU")
        
        # Load model (Ultralytics automatically uses GPU if available, but we'll specify device in inference)
        self.model = YOLO(str(self.model_path))
        self.class_names = self.model.names
    
    def detect(self, image: np.ndarray, merge_connected: bool = True, color_image: Optional[np.ndarray] = None) -> List[Dict]:
        """
        Run YOLO detection on an image.
        
        Args:
            image: Input image as numpy array (H, W, 3) in RGB format (can be grayscale converted to RGB)
            merge_connected: If True, merge connected detections of the same class
            color_image: Optional color image for visual analysis during merging (uses image if not provided)
        
        Returns:
            List[Dict]: List of detection dictionaries, each containing:
                - 'box': (x1, y1, x2, y2) bounding box coordinates
                - 'class': class name (str)
                - 'confidence': confidence score (float)
                - 'class_id': class ID (int)
                - 'merged_count': number of detections merged (if merged)
        """
        # Run inference on specified device
        results = self.model(image, device=self.device, verbose=False)
        
        detections = []
        for result in results:
            boxes = result.boxes
            for box in boxes:
                # Get bounding box coordinates
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                
                # Get class and confidence
                class_id = int(box.cls[0].cpu().numpy())
                confidence = float(box.conf[0].cpu().numpy())
                class_name = self.class_names[class_id]
                
                detections.append({
                    'box': (int(x1), int(y1), int(x2), int(y2)),
                    'class': class_name,
                    'confidence': confidence,
                    'class_id': class_id
                })
        
        # Merge connected detections if requested
        if merge_connected and detections:
            # Use color image for visual analysis if provided, otherwise use detection image
            analysis_image = color_image if color_image is not None else image
            detections = merge_connected_detections(
                detections,
                image=analysis_image,  # Pass color image for visual analysis
                same_class_only=True,
                max_horizontal_gap=2.0,  # Allow gap up to 2x average width
                max_vertical_distance=0.3,  # Allow vertical offset up to 30% of height
                min_color_similarity=0.6,  # Minimum color similarity at edges
                min_edge_continuity=0.5  # Minimum edge continuity
            )
        
        return detections
    
    def get_class_names(self) -> Dict[int, str]:
        """
        Get the mapping of class IDs to class names.
        
        Returns:
            Dict[int, str]: Dictionary mapping class IDs to names
        """
        return self.class_names

