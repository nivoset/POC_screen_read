"""Utilities for merging and expanding detection bounding boxes."""
import numpy as np
from typing import List, Dict, Tuple, Set, Optional
import cv2


def calculate_iou(box1: Tuple[int, int, int, int], box2: Tuple[int, int, int, int]) -> float:
    """
    Calculate Intersection over Union (IoU) of two bounding boxes.
    
    Args:
        box1: (x1, y1, x2, y2) coordinates
        box2: (x1, y1, x2, y2) coordinates
    
    Returns:
        float: IoU value between 0 and 1
    """
    x1_1, y1_1, x2_1, y2_1 = box1
    x1_2, y1_2, x2_2, y2_2 = box2
    
    # Calculate intersection
    x1_i = max(x1_1, x1_2)
    y1_i = max(y1_1, y1_2)
    x2_i = min(x2_1, x2_2)
    y2_i = min(y2_1, y2_2)
    
    if x2_i <= x1_i or y2_i <= y1_i:
        return 0.0
    
    intersection = (x2_i - x1_i) * (y2_i - y1_i)
    
    # Calculate union
    area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
    area2 = (x2_2 - x1_2) * (y2_2 - y1_2)
    union = area1 + area2 - intersection
    
    if union == 0:
        return 0.0
    
    return intersection / union


def are_boxes_horizontally_aligned(box1: Tuple[int, int, int, int], 
                                   box2: Tuple[int, int, int, int],
                                   max_vertical_distance: float = 0.3) -> bool:
    """
    Check if two boxes are horizontally aligned (likely same line of text).
    
    Args:
        box1: (x1, y1, x2, y2) coordinates
        box2: (x1, y1, x2, y2) coordinates
        max_vertical_distance: Maximum vertical distance as fraction of average height
    
    Returns:
        bool: True if boxes are horizontally aligned
    """
    x1_1, y1_1, x2_1, y2_1 = box1
    x1_2, y1_2, x2_2, y2_2 = box2
    
    # Calculate box centers and heights
    center_y1 = (y1_1 + y2_1) / 2
    center_y2 = (y1_2 + y2_2) / 2
    height1 = y2_1 - y1_1
    height2 = y2_2 - y1_2
    avg_height = (height1 + height2) / 2
    
    # Check vertical alignment
    vertical_distance = abs(center_y1 - center_y2)
    return vertical_distance <= max_vertical_distance * avg_height


def calculate_horizontal_distance(box1: Tuple[int, int, int, int], 
                                 box2: Tuple[int, int, int, int]) -> float:
    """
    Calculate horizontal distance between two boxes.
    
    Args:
        box1: (x1, y1, x2, y2) coordinates
        box2: (x1, y1, x2, y2) coordinates
    
    Returns:
        float: Horizontal distance (negative if overlapping)
    """
    x1_1, _, x2_1, _ = box1
    x1_2, _, x2_2, _ = box2
    
    # If boxes overlap horizontally, return negative distance
    if x2_1 >= x1_2 and x2_2 >= x1_1:
        return -min(x2_1 - x1_2, x2_2 - x1_1)
    
    # Calculate gap or overlap
    if x2_1 < x1_2:
        return x1_2 - x2_1  # Gap
    else:
        return x1_1 - x2_2  # Gap (box2 is to the left)


def analyze_edge_alignment(image: np.ndarray,
                           box1: Tuple[int, int, int, int],
                           box2: Tuple[int, int, int, int],
                           edge_thickness: int = 3) -> Tuple[float, float]:
    """
    Analyze color and edge alignment between two boxes.
    
    Args:
        image: Image as numpy array (H, W, 3) in RGB format
        box1: (x1, y1, x2, y2) coordinates
        box2: (x1, y1, x2, y2) coordinates
        edge_thickness: Number of pixels to sample from edges
    
    Returns:
        Tuple[float, float]: (color_similarity, edge_continuity)
        - color_similarity: 0-1, higher means more similar colors at edges
        - edge_continuity: 0-1, higher means better edge alignment
    """
    x1_1, y1_1, x2_1, y2_1 = box1
    x1_2, y1_2, x2_2, y2_2 = box2
    
    # Determine which edges are adjacent
    # Box1 is to the left of Box2
    if x2_1 <= x1_2:
        # Sample right edge of box1 and left edge of box2
        edge1_x = x2_1 - edge_thickness
        edge1_x_end = x2_1
        edge2_x = x1_2
        edge2_x_end = x1_2 + edge_thickness
        
        # Find overlapping y range
        y_overlap_start = max(y1_1, y1_2)
        y_overlap_end = min(y2_1, y2_2)
        
        if y_overlap_end <= y_overlap_start:
            return (0.0, 0.0)
        
        # Sample edge pixels
        edge1_pixels = image[y_overlap_start:y_overlap_end, edge1_x:edge1_x_end]
        edge2_pixels = image[y_overlap_start:y_overlap_end, edge2_x:edge2_x_end]
        
    # Box2 is to the left of Box1
    elif x2_2 <= x1_1:
        # Sample right edge of box2 and left edge of box1
        edge1_x = x2_2 - edge_thickness
        edge1_x_end = x2_2
        edge2_x = x1_1
        edge2_x_end = x1_1 + edge_thickness
        
        # Find overlapping y range
        y_overlap_start = max(y1_1, y1_2)
        y_overlap_end = min(y2_1, y2_2)
        
        if y_overlap_end <= y_overlap_start:
            return (0.0, 0.0)
        
        # Sample edge pixels
        edge1_pixels = image[y_overlap_start:y_overlap_end, edge1_x:edge1_x_end]
        edge2_pixels = image[y_overlap_start:y_overlap_end, edge2_x:edge2_x_end]
    
    else:
        # Boxes overlap horizontally, check vertical alignment
        # Box1 is above Box2
        if y2_1 <= y1_2:
            # Sample bottom edge of box1 and top edge of box2
            edge1_y = y2_1 - edge_thickness
            edge1_y_end = y2_1
            edge2_y = y1_2
            edge2_y_end = y1_2 + edge_thickness
            
            # Find overlapping x range
            x_overlap_start = max(x1_1, x1_2)
            x_overlap_end = min(x2_1, x2_2)
            
            if x_overlap_end <= x_overlap_start:
                return (0.0, 0.0)
            
            # Sample edge pixels
            edge1_pixels = image[edge1_y:edge1_y_end, x_overlap_start:x_overlap_end]
            edge2_pixels = image[edge2_y:edge2_y_end, x_overlap_start:x_overlap_end]
        
        # Box2 is above Box1
        elif y2_2 <= y1_1:
            # Sample bottom edge of box2 and top edge of box1
            edge1_y = y2_2 - edge_thickness
            edge1_y_end = y2_2
            edge2_y = y1_1
            edge2_y_end = y1_1 + edge_thickness
            
            # Find overlapping x range
            x_overlap_start = max(x1_1, x1_2)
            x_overlap_end = min(x2_1, x2_2)
            
            if x_overlap_end <= x_overlap_start:
                return (0.0, 0.0)
            
            # Sample edge pixels
            edge1_pixels = image[edge1_y:edge1_y_end, x_overlap_start:x_overlap_end]
            edge2_pixels = image[edge2_y:edge2_y_end, x_overlap_start:x_overlap_end]
        
        else:
            # Boxes overlap, can't analyze edges
            return (0.5, 0.5)
    
    # Ensure we have valid pixel arrays
    if edge1_pixels.size == 0 or edge2_pixels.size == 0:
        return (0.0, 0.0)
    
    # Reshape to (N, 3) for color comparison
    edge1_flat = edge1_pixels.reshape(-1, 3)
    edge2_flat = edge2_pixels.reshape(-1, 3)
    
    # Calculate color similarity (Euclidean distance in RGB space, normalized)
    # Use minimum length to avoid index errors
    min_len = min(len(edge1_flat), len(edge2_flat))
    if min_len == 0:
        return (0.0, 0.0)
    
    edge1_sample = edge1_flat[:min_len]
    edge2_sample = edge2_flat[:min_len]
    
    # Calculate mean color difference
    color_diff = np.mean(np.abs(edge1_sample.astype(float) - edge2_sample.astype(float)))
    # Normalize to 0-1 (max difference is 255*3 = 765)
    color_similarity = 1.0 - min(1.0, color_diff / 255.0)
    
    # Calculate edge continuity using edge detection
    # Convert to grayscale for edge detection
    edge1_gray = cv2.cvtColor(edge1_pixels, cv2.COLOR_RGB2GRAY) if len(edge1_pixels.shape) == 3 else edge1_pixels
    edge2_gray = cv2.cvtColor(edge2_pixels, cv2.COLOR_RGB2GRAY) if len(edge2_pixels.shape) == 3 else edge2_pixels
    
    # Detect edges using Canny
    edges1 = cv2.Canny(edge1_gray, 50, 150)
    edges2 = cv2.Canny(edge2_gray, 50, 150)
    
    # Calculate edge alignment
    # Check if edges align at the connection point
    if edges1.size > 0 and edges2.size > 0:
        # Resize to same size if needed
        h1, w1 = edges1.shape
        h2, w2 = edges2.shape
        
        if h1 == h2 and w1 == w2:
            # Calculate correlation between edge patterns
            edge_continuity = np.corrcoef(edges1.flatten(), edges2.flatten())[0, 1]
            if np.isnan(edge_continuity):
                edge_continuity = 0.0
            # Normalize to 0-1
            edge_continuity = (edge_continuity + 1.0) / 2.0
        else:
            edge_continuity = 0.5
    else:
        edge_continuity = 0.5
    
    return (color_similarity, edge_continuity)


def are_connected(box1: Tuple[int, int, int, int], 
                 box2: Tuple[int, int, int, int],
                 image: Optional[np.ndarray] = None,
                 max_horizontal_gap: float = 2.0,
                 max_vertical_distance: float = 0.3,
                 min_color_similarity: float = 0.6,
                 min_edge_continuity: float = 0.5) -> bool:
    """
    Check if two boxes are connected (likely part of the same text element).
    
    Args:
        box1: (x1, y1, x2, y2) coordinates
        box2: (x1, y1, x2, y2) coordinates
        image: Optional image array for visual analysis
        max_horizontal_gap: Maximum horizontal gap as multiple of average width
        max_vertical_distance: Maximum vertical distance as fraction of average height
        min_color_similarity: Minimum color similarity at edges (0-1)
        min_edge_continuity: Minimum edge continuity score (0-1)
    
    Returns:
        bool: True if boxes are connected
    """
    # Check horizontal alignment
    if not are_boxes_horizontally_aligned(box1, box2, max_vertical_distance):
        return False
    
    # Check horizontal distance
    x1_1, _, x2_1, _ = box1
    x1_2, _, x2_2, _ = box2
    width1 = x2_1 - x1_1
    width2 = x2_2 - x1_2
    avg_width = (width1 + width2) / 2
    
    horizontal_distance = calculate_horizontal_distance(box1, box2)
    
    # If overlapping or very close, they're connected
    if horizontal_distance <= 0:
        return True
    
    # Check if gap is small relative to box size
    if horizontal_distance > max_horizontal_gap * avg_width:
        return False
    
    # If image provided, analyze visual continuity
    if image is not None:
        try:
            color_sim, edge_cont = analyze_edge_alignment(image, box1, box2)
            
            # Both color similarity and edge continuity should be good
            if color_sim < min_color_similarity or edge_cont < min_edge_continuity:
                return False
        except Exception:
            # If analysis fails, fall back to geometric check
            pass
    
    return True


def merge_boxes(boxes: List[Tuple[int, int, int, int]]) -> Tuple[int, int, int, int]:
    """
    Merge multiple bounding boxes into one.
    
    Args:
        boxes: List of (x1, y1, x2, y2) coordinates
    
    Returns:
        Tuple[int, int, int, int]: Merged box (x1, y1, x2, y2)
    """
    if not boxes:
        return (0, 0, 0, 0)
    
    x1_min = min(box[0] for box in boxes)
    y1_min = min(box[1] for box in boxes)
    x2_max = max(box[2] for box in boxes)
    y2_max = max(box[3] for box in boxes)
    
    return (x1_min, y1_min, x2_max, y2_max)


def merge_connected_detections(detections: List[Dict],
                               image: Optional[np.ndarray] = None,
                               same_class_only: bool = True,
                               max_horizontal_gap: float = 2.0,
                               max_vertical_distance: float = 0.3,
                               min_color_similarity: float = 0.6,
                               min_edge_continuity: float = 0.5) -> List[Dict]:
    """
    Merge detections that are likely part of the same text element.
    
    Args:
        detections: List of detection dictionaries
        same_class_only: Only merge detections of the same class
        max_horizontal_gap: Maximum horizontal gap as multiple of average width
        max_vertical_distance: Maximum vertical distance as fraction of average height
    
    Returns:
        List[Dict]: List of merged detections
    """
    if not detections:
        return []
    
    # Create a copy to avoid modifying original
    remaining = list(range(len(detections)))
    merged = []
    merged_indices: Set[int] = set()
    
    for i in range(len(detections)):
        if i in merged_indices:
            continue
        
        # Start a new group with this detection
        group = [i]
        merged_indices.add(i)
        box1 = detections[i]['box']
        class_id1 = detections[i].get('class_id')
        class_name1 = detections[i].get('class')
        
        # Find all connected detections
        changed = True
        while changed:
            changed = False
            for j in range(len(detections)):
                if j in merged_indices or j == i:
                    continue
                
                # Check if same class (if required)
                if same_class_only:
                    class_id2 = detections[j].get('class_id')
                    class_name2 = detections[j].get('class')
                    if class_id1 != class_id2 or class_name1 != class_name2:
                        continue
                
                box2 = detections[j]['box']
                
                # Check if connected to any box in the group
                for idx in group:
                    if are_connected(detections[idx]['box'], box2, 
                                   image=image,
                                   max_horizontal_gap=max_horizontal_gap,
                                   max_vertical_distance=max_vertical_distance,
                                   min_color_similarity=min_color_similarity,
                                   min_edge_continuity=min_edge_continuity):
                        group.append(j)
                        merged_indices.add(j)
                        changed = True
                        break
        
        # Merge all boxes in the group
        group_boxes = [detections[idx]['box'] for idx in group]
        merged_box = merge_boxes(group_boxes)
        
        # Calculate average confidence
        avg_confidence = sum(detections[idx]['confidence'] for idx in group) / len(group)
        
        # Create merged detection
        merged_detection = {
            'box': merged_box,
            'class': class_name1,
            'confidence': avg_confidence,
            'class_id': class_id1,
            'merged_count': len(group),  # Track how many detections were merged
            'original_indices': group  # Keep track of original detections
        }
        
        merged.append(merged_detection)
    
    return merged


def expand_box(box: Tuple[int, int, int, int],
               image_shape: Tuple[int, int],
               padding_ratio: float = 0.1,
               min_padding: int = 5,
               max_padding: int = 50,
               avoid_boxes: Optional[List[Tuple[int, int, int, int]]] = None) -> Tuple[int, int, int, int]:
    """
    Expand a bounding box with padding, avoiding overlap with other boxes.
    
    Args:
        box: (x1, y1, x2, y2) coordinates
        image_shape: (height, width) of the image
        padding_ratio: Padding as fraction of box size
        min_padding: Minimum padding in pixels
        max_padding: Maximum padding in pixels
        avoid_boxes: List of boxes to avoid overlapping with
    
    Returns:
        Tuple[int, int, int, int]: Expanded box (x1, y1, x2, y2)
    """
    x1, y1, x2, y2 = box
    img_height, img_width = image_shape
    
    # Calculate box dimensions
    width = x2 - x1
    height = y2 - y1
    
    # Calculate padding
    padding_x = max(min_padding, min(max_padding, int(width * padding_ratio)))
    padding_y = max(min_padding, min(max_padding, int(height * padding_ratio)))
    
    # Expand box
    new_x1 = max(0, x1 - padding_x)
    new_y1 = max(0, y1 - padding_y)
    new_x2 = min(img_width, x2 + padding_x)
    new_y2 = min(img_height, y2 + padding_y)
    
    # If avoid_boxes provided, try to avoid overlap
    if avoid_boxes:
        # Check for overlaps and reduce padding if needed
        for avoid_box in avoid_boxes:
            av_x1, av_y1, av_x2, av_y2 = avoid_box
            
            # Skip if it's the same box
            if (av_x1 == x1 and av_y1 == y1 and av_x2 == x2 and av_y2 == y2):
                continue
            
            # Check if expanded box overlaps with avoid box
            if not (new_x2 <= av_x1 or new_x1 >= av_x2 or new_y2 <= av_y1 or new_y1 >= av_y2):
                # There's overlap, reduce expansion
                # Reduce on the side that causes overlap
                if new_x1 < av_x2 and new_x1 >= av_x1:
                    new_x1 = av_x2
                if new_x2 > av_x1 and new_x2 <= av_x2:
                    new_x2 = av_x1
                if new_y1 < av_y2 and new_y1 >= av_y1:
                    new_y1 = av_y2
                if new_y2 > av_y1 and new_y2 <= av_y2:
                    new_y2 = av_y1
    
    return (new_x1, new_y1, new_x2, new_y2)

