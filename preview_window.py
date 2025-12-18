"""PyQt preview window for displaying YOLO detections."""
from PyQt6.QtWidgets import QMainWindow, QLabel, QVBoxLayout, QWidget, QHBoxLayout
from PyQt6.QtCore import Qt, QTimer, pyqtSignal, QObject, QThread, pyqtSlot
from PyQt6.QtGui import QImage, QPixmap, QColor, QMouseEvent
import numpy as np
from typing import List, Dict, Optional, Tuple
import cv2
from detection_utils import expand_box


class DetectionWorker(QObject):
    """Worker object for handling detection updates."""
    detection_ready = pyqtSignal(np.ndarray, list)  # image, detections
    
    def __init__(self, screen_capture, detector):
        super().__init__()
        self.screen_capture = screen_capture
        self.detector = detector
    
    def process_frame(self):
        """Capture screen, run detection, and emit signal."""
        try:
            # Capture screen (color image)
            color_frame = self.screen_capture.capture_screen()
            
            # Convert to grayscale for YOLO detection
            gray_frame = cv2.cvtColor(color_frame, cv2.COLOR_RGB2GRAY)
            # Convert grayscale to 3-channel (YOLO expects 3 channels)
            gray_frame_3ch = cv2.cvtColor(gray_frame, cv2.COLOR_GRAY2RGB)
            
            # Run detection on grayscale image, but use color image for visual analysis
            detections = self.detector.detect(gray_frame_3ch, color_image=color_frame)
            
            # Emit color frame for display (with detections from grayscale)
            self.detection_ready.emit(color_frame, detections)
        except Exception as e:
            print(f"Error in detection worker: {e}")


class TextExtractionWorker(QObject):
    """Worker for extracting text from regions in a separate thread."""
    text_extracted = pyqtSignal(str)  # extracted text
    extract_requested = pyqtSignal(np.ndarray, int, int, int, int)  # image, x1, y1, x2, y2
    
    def __init__(self, text_extractor, ollama_extractor=None):
        super().__init__()
        self.text_extractor = text_extractor
        self.ollama_extractor = ollama_extractor
        self.extract_requested.connect(self._extract_text)
    
    @pyqtSlot(np.ndarray, int, int, int, int)
    def _extract_text(self, image, x1, y1, x2, y2):
        """Extract text from a region, trying EasyOCR first, then Ollama if no text found."""
        try:
            # Try EasyOCR first
            if self.text_extractor:
                text = self.text_extractor.extract_from_region(image, x1, y1, x2, y2)
                text = text.strip()
                
                # If we got text, return it
                if text:
                    self.text_extracted.emit(text)
                    return
            
            # If no text from EasyOCR, try Ollama
            if self.ollama_extractor:
                self.text_extracted.emit("Using vision model...")
                ollama_text = self.ollama_extractor.extract_from_region(image, x1, y1, x2, y2)
                ollama_text = ollama_text.strip()
                
                if ollama_text:
                    self.text_extracted.emit(ollama_text)
                    return
            
            # No text found from either method
            self.text_extracted.emit("")
            
        except Exception as e:
            print(f"Error extracting text: {e}")
            self.text_extracted.emit("")


class PreviewWindow(QMainWindow):
    """Main preview window displaying live YOLO detections."""
    
    def __init__(self, screen_capture, detector, text_extractor=None, ollama_extractor=None, fps: int = 15):
        """
        Initialize the preview window.
        
        Args:
            screen_capture: ScreenCapture instance
            detector: YOLODetector instance
            text_extractor: Optional TextExtractor instance for OCR
            ollama_extractor: Optional OllamaExtractor instance for vision model fallback
            fps: Frames per second for updates
        """
        super().__init__()
        self.screen_capture = screen_capture
        self.detector = detector
        self.text_extractor = text_extractor
        self.ollama_extractor = ollama_extractor
        self.fps = fps
        
        # Store current frame and detections for hover detection
        self.current_frame: Optional[np.ndarray] = None
        self.current_detections: List[Dict] = []
        self.scale_factor_x = 1.0
        self.scale_factor_y = 1.0
        self.pixmap_offset_x = 0
        self.pixmap_offset_y = 0
        
        self.setWindowTitle("YOLO Desktop Preview")
        self.setGeometry(100, 100, 1280, 720)
        
        # Create central widget and layout
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        layout = QVBoxLayout(central_widget)
        layout.setContentsMargins(0, 0, 0, 0)
        
        # Create label for displaying the video feed
        self.video_label = QLabel()
        self.video_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.video_label.setStyleSheet("background-color: black;")
        self.video_label.setMouseTracking(True)  # Enable mouse tracking
        self.video_label.mouseMoveEvent = self.on_mouse_move
        layout.addWidget(self.video_label)
        
        # Create bottom section with image previews and text
        bottom_widget = QWidget()
        bottom_layout = QVBoxLayout(bottom_widget)
        bottom_layout.setContentsMargins(5, 5, 5, 5)
        
        # Create horizontal layout for image previews
        image_preview_layout = QHBoxLayout()
        image_preview_layout.setSpacing(10)
        
        # Original image preview label
        self.original_preview_label = QLabel()
        self.original_preview_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.original_preview_label.setStyleSheet(
            "background-color: black; "
            "border: 2px solid white; "
            "min-height: 150px;"
        )
        self.original_preview_label.setText("Original\n(Hover over detection)")
        self.original_preview_label.setScaledContents(True)
        image_preview_layout.addWidget(self.original_preview_label)
        
        # High contrast image preview label
        self.contrast_preview_label = QLabel()
        self.contrast_preview_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.contrast_preview_label.setStyleSheet(
            "background-color: black; "
            "border: 2px solid white; "
            "min-height: 150px;"
        )
        self.contrast_preview_label.setText("High Contrast\n(Hover over detection)")
        self.contrast_preview_label.setScaledContents(True)
        image_preview_layout.addWidget(self.contrast_preview_label)
        
        bottom_layout.addLayout(image_preview_layout)
        
        # Create text display label
        self.text_label = QLabel()
        self.text_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.text_label.setStyleSheet(
            "background-color: rgba(0, 0, 0, 200); "
            "color: white; "
            "padding: 10px; "
            "font-size: 14px; "
            "border: 1px solid white;"
        )
        self.text_label.setWordWrap(True)
        self.text_label.setMaximumHeight(100)
        self.text_label.setText("Hover over a detection box to see extracted text")
        bottom_layout.addWidget(self.text_label)
        
        layout.addWidget(bottom_widget)
        
        # Create detection worker
        self.worker = DetectionWorker(screen_capture, detector)
        self.worker.detection_ready.connect(self.update_frame)
        
        # Setup timer for periodic updates
        self.timer = QTimer()
        self.timer.timeout.connect(self.worker.process_frame)
        self.timer.setInterval(1000 // fps)
        
        # Setup text extraction worker if text extractor or ollama extractor is available
        self.text_worker = None
        self.text_thread = None
        if text_extractor or ollama_extractor:
            self.text_thread = QThread()
            self.text_worker = TextExtractionWorker(text_extractor, ollama_extractor)
            self.text_worker.moveToThread(self.text_thread)
            self.text_worker.text_extracted.connect(self.on_text_extracted)
            self.text_thread.start()
        
        # Color palette for different classes
        self.class_colors = self._generate_class_colors()
        
        # Track which box is currently hovered
        self.hovered_box_index = -1
    
    def _generate_class_colors(self) -> Dict[int, QColor]:
        """Generate distinct colors for each class."""
        class_names = self.detector.get_class_names()
        colors = {}
        
        # Generate colors using HSV color space for better distribution
        num_classes = len(class_names)
        for class_id in class_names.keys():
            hue = int((class_id * 360 / max(num_classes, 1)) % 360)
            color = QColor.fromHsv(hue, 255, 255)
            colors[class_id] = color
        
        return colors
    
    def _draw_detections(self, image: np.ndarray, detections: List[Dict]) -> np.ndarray:
        """
        Draw bounding boxes and labels on the image.
        
        Args:
            image: Input image as numpy array
            detections: List of detection dictionaries
            
        Returns:
            numpy.ndarray: Image with drawn detections
        """
        # Convert to BGR for OpenCV drawing
        img_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        
        for det in detections:
            x1, y1, x2, y2 = det['box']
            class_name = det['class']
            confidence = det['confidence']
            class_id = det['class_id']
            
            # Get color for this class
            color = self.class_colors.get(class_id, QColor(255, 0, 0))
            bgr_color = (color.blue(), color.green(), color.red())
            
            # Draw bounding box
            cv2.rectangle(img_bgr, (x1, y1), (x2, y2), bgr_color, 2)
            
            # Prepare label text
            label = f"{class_name} {confidence:.2f}"
            
            # Calculate text size for background
            (text_width, text_height), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
            )
            
            # Draw label background
            cv2.rectangle(
                img_bgr,
                (x1, y1 - text_height - baseline - 5),
                (x1 + text_width, y1),
                bgr_color,
                -1
            )
            
            # Draw label text
            cv2.putText(
                img_bgr,
                label,
                (x1, y1 - baseline - 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2
            )
        
        # Convert back to RGB
        return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    
    def update_frame(self, frame: np.ndarray, detections: List[Dict]):
        """
        Update the displayed frame with detections.
        
        Args:
            frame: Captured screen frame
            detections: List of detection dictionaries
        """
        # Store current frame and detections for hover detection
        self.current_frame = frame.copy()
        self.current_detections = detections
        
        # Draw detections on frame
        annotated_frame = self._draw_detections(frame, detections)
        
        # Convert numpy array to QPixmap
        height, width, channel = annotated_frame.shape
        bytes_per_line = 3 * width
        q_image = QImage(
            annotated_frame.data,
            width,
            height,
            bytes_per_line,
            QImage.Format.Format_RGB888
        )
        
        # Scale to fit label while maintaining aspect ratio
        pixmap = QPixmap.fromImage(q_image)
        label_size = self.video_label.size()
        scaled_pixmap = pixmap.scaled(
            label_size,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation
        )
        
        # Calculate scale factors and offsets for coordinate mapping
        pixmap_size = scaled_pixmap.size()
        self.scale_factor_x = width / pixmap_size.width()
        self.scale_factor_y = height / pixmap_size.height()
        self.pixmap_offset_x = (label_size.width() - pixmap_size.width()) // 2
        self.pixmap_offset_y = (label_size.height() - pixmap_size.height()) // 2
        
        self.video_label.setPixmap(scaled_pixmap)
    
    def on_mouse_move(self, event: QMouseEvent):
        """Handle mouse move events to detect hover over bounding boxes."""
        if self.current_frame is None or not self.current_detections:
            return
        
        # Get mouse position relative to the label
        mouse_x = event.pos().x()
        mouse_y = event.pos().y()
        
        # Convert to original image coordinates
        img_x = int((mouse_x - self.pixmap_offset_x) * self.scale_factor_x)
        img_y = int((mouse_y - self.pixmap_offset_y) * self.scale_factor_y)
        
        # Check if mouse is over any bounding box
        hovered_index = -1
        for i, det in enumerate(self.current_detections):
            x1, y1, x2, y2 = det['box']
            if x1 <= img_x <= x2 and y1 <= img_y <= y2:
                hovered_index = i
                break
        
        # If hovering over a different box, extract text
        if hovered_index != -1 and hovered_index != self.hovered_box_index:
            self.hovered_box_index = hovered_index
            det = self.current_detections[hovered_index]
            x1, y1, x2, y2 = det['box']
            
            # Expand the box with padding, avoiding other detections
            image_shape = self.current_frame.shape[:2]  # (height, width)
            other_boxes = [d['box'] for i, d in enumerate(self.current_detections) if i != hovered_index]
            
            expanded_box = expand_box(
                (x1, y1, x2, y2),
                image_shape,
                padding_ratio=0.15,  # 15% padding
                min_padding=10,
                max_padding=30,
                avoid_boxes=other_boxes
            )
            exp_x1, exp_y1, exp_x2, exp_y2 = expanded_box
            
            # Update image previews
            self._update_image_previews(exp_x1, exp_y1, exp_x2, exp_y2)
            
            # Show loading message
            merged_info = ""
            if det.get('merged_count', 1) > 1:
                merged_info = f" (merged {det['merged_count']} detections)"
            self.text_label.setText(f"Extracting text from {det['class']}{merged_info}...")
            
            # Extract text in background thread if text extractor or ollama extractor is available
            if (self.text_extractor or self.ollama_extractor) and self.text_worker:
                # Use expanded box for text extraction
                self.text_worker.extract_requested.emit(self.current_frame, exp_x1, exp_y1, exp_x2, exp_y2)
            else:
                self.text_label.setText(f"{det['class']} (confidence: {det['confidence']:.2f}) - No text extractor available")
        elif hovered_index == -1:
            self.hovered_box_index = -1
            self.text_label.setText("Hover over a detection box to see extracted text")
            # Clear image previews
            self.original_preview_label.setText("Original\n(Hover over detection)")
            self.original_preview_label.setPixmap(QPixmap())
            self.contrast_preview_label.setText("High Contrast\n(Hover over detection)")
            self.contrast_preview_label.setPixmap(QPixmap())
    
    def _preprocess_image_for_display(self, image: np.ndarray) -> np.ndarray:
        """
        Preprocess image for display (high contrast version).
        Stretches contrast until one part is pure white and another is pure black.
        
        Args:
            image: Input image as numpy array (H, W, 3) in RGB format
        
        Returns:
            numpy.ndarray: Preprocessed image with maximized contrast (3-channel RGB)
        """
        # Convert to grayscale first
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image.copy()
        
        # Find min and max pixel values
        min_val = np.min(gray)
        max_val = np.max(gray)
        
        # If image already has full range, no stretching needed
        if max_val == min_val:
            # All pixels are the same, return as is
            processed = gray.copy()
        else:
            # Stretch histogram: map min_val -> 0 (pure black), max_val -> 255 (pure white)
            # Formula: new_value = (old_value - min) * (255 / (max - min))
            processed = ((gray.astype(np.float32) - min_val) * (255.0 / (max_val - min_val))).astype(np.uint8)
        
        # Convert back to 3-channel RGB for display
        processed = cv2.cvtColor(processed, cv2.COLOR_GRAY2RGB)
        
        return processed
    
    def _update_image_previews(self, x1: int, y1: int, x2: int, y2: int):
        """Update the image preview labels with cropped region."""
        if self.current_frame is None:
            return
        
        try:
            # Crop the region
            region = self.current_frame[y1:y2, x1:x2].copy()
            
            if region.size == 0:
                return
            
            # Create original preview
            height, width, channel = region.shape
            bytes_per_line = 3 * width
            q_image_orig = QImage(
                region.data,
                width,
                height,
                bytes_per_line,
                QImage.Format.Format_RGB888
            )
            pixmap_orig = QPixmap.fromImage(q_image_orig)
            
            # Scale to fit preview label
            preview_size = self.original_preview_label.size()
            if preview_size.width() > 0 and preview_size.height() > 0:
                scaled_orig = pixmap_orig.scaled(
                    preview_size,
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation
                )
                self.original_preview_label.setPixmap(scaled_orig)
            
            # Create high contrast preview
            contrast_region = self._preprocess_image_for_display(region)
            height_contrast, width_contrast, channel_contrast = contrast_region.shape
            bytes_per_line_contrast = 3 * width_contrast
            q_image_contrast = QImage(
                contrast_region.data,
                width_contrast,
                height_contrast,
                bytes_per_line_contrast,
                QImage.Format.Format_RGB888
            )
            pixmap_contrast = QPixmap.fromImage(q_image_contrast)
            
            # Scale to fit preview label
            if preview_size.width() > 0 and preview_size.height() > 0:
                scaled_contrast = pixmap_contrast.scaled(
                    preview_size,
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation
                )
                self.contrast_preview_label.setPixmap(scaled_contrast)
                
        except Exception as e:
            print(f"Error updating image previews: {e}")
    
    def on_text_extracted(self, text: str):
        """Handle text extraction result."""
        if self.hovered_box_index >= 0 and self.hovered_box_index < len(self.current_detections):
            det = self.current_detections[self.hovered_box_index]
            if text.strip():
                self.text_label.setText(f"{det['class']} ({det['confidence']:.2f}): {text}")
            else:
                self.text_label.setText(f"{det['class']} ({det['confidence']:.2f}): No text found")
        else:
            self.text_label.setText("Hover over a detection box to see extracted text")
    
    def start(self):
        """Start the detection loop."""
        self.timer.start()
        self.show()
    
    def closeEvent(self, event):
        """Handle window close event."""
        self.timer.stop()
        if self.text_thread:
            self.text_thread.quit()
            self.text_thread.wait()
        event.accept()

