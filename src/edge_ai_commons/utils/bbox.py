"""
Bounding Box Utilities - Common operations for bounding boxes.

Provides:
- IoU calculation
- Non-Maximum Suppression (NMS)
- Box format conversions
- Box clipping
"""

from typing import List, Tuple, Union
import numpy as np


def box_iou(
    boxes1: np.ndarray,
    boxes2: np.ndarray
) -> np.ndarray:
    """
    Calculate IoU (Intersection over Union) between two sets of boxes.

    Args:
        boxes1: Array of boxes (N, 4) in format [x1, y1, x2, y2]
        boxes2: Array of boxes (M, 4) in format [x1, y1, x2, y2]

    Returns:
        IoU matrix (N, M)

    Example:
        >>> boxes1 = np.array([[0, 0, 10, 10], [5, 5, 15, 15]])
        >>> boxes2 = np.array([[5, 5, 15, 15]])
        >>> iou = box_iou(boxes1, boxes2)
        >>> print(iou)  # [[0.143], [1.0]]
    """
    # Calculate intersection
    x1 = np.maximum(boxes1[:, None, 0], boxes2[None, :, 0])
    y1 = np.maximum(boxes1[:, None, 1], boxes2[None, :, 1])
    x2 = np.minimum(boxes1[:, None, 2], boxes2[None, :, 2])
    y2 = np.minimum(boxes1[:, None, 3], boxes2[None, :, 3])

    intersection = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)

    # Calculate areas
    area1 = (boxes1[:, 2] - boxes1[:, 0]) * (boxes1[:, 3] - boxes1[:, 1])
    area2 = (boxes2[:, 2] - boxes2[:, 0]) * (boxes2[:, 3] - boxes2[:, 1])

    # Calculate union
    union = area1[:, None] + area2[None, :] - intersection

    # Calculate IoU
    iou = intersection / (union + 1e-6)

    return iou


def nms(
    boxes: np.ndarray,
    scores: np.ndarray,
    iou_threshold: float = 0.45
) -> np.ndarray:
    """
    Non-Maximum Suppression (NMS) for object detection.

    Args:
        boxes: Array of boxes (N, 4) in format [x1, y1, x2, y2]
        scores: Array of confidence scores (N,)
        iou_threshold: IoU threshold for suppression

    Returns:
        Array of indices of kept boxes

    Example:
        >>> boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60]])
        >>> scores = np.array([0.9, 0.8, 0.7])
        >>> keep = nms(boxes, scores, iou_threshold=0.5)
        >>> print(keep)  # [0, 2]
    """
    if len(boxes) == 0:
        return np.array([], dtype=np.int64)

    # Sort by score (descending)
    order = scores.argsort()[::-1]

    keep = []
    while len(order) > 0:
        # Keep the box with highest score
        idx = order[0]
        keep.append(idx)

        if len(order) == 1:
            break

        # Calculate IoU with remaining boxes
        current_box = boxes[idx:idx+1]
        remaining_boxes = boxes[order[1:]]
        ious = box_iou(current_box, remaining_boxes)[0]

        # Keep boxes with IoU below threshold
        mask = ious < iou_threshold
        order = order[1:][mask]

    return np.array(keep, dtype=np.int64)


def nms_numpy(
    boxes: np.ndarray,
    scores: np.ndarray,
    iou_threshold: float = 0.45,
    score_threshold: float = 0.25,
    class_ids: np.ndarray = None,
    class_agnostic: bool = False
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Full NMS with class-aware or class-agnostic suppression.

    Args:
        boxes: Array of boxes (N, 4) in format [x1, y1, x2, y2]
        scores: Array of confidence scores (N,)
        iou_threshold: IoU threshold for suppression
        score_threshold: Minimum score threshold
        class_ids: Array of class IDs (N,) for class-aware NMS
        class_agnostic: If True, perform class-agnostic NMS

    Returns:
        Tuple of (kept_boxes, kept_scores, kept_class_ids)
    """
    if len(boxes) == 0:
        return np.array([]), np.array([]), np.array([])

    # Filter by score threshold
    mask = scores >= score_threshold
    boxes = boxes[mask]
    scores = scores[mask]
    if class_ids is not None:
        class_ids = class_ids[mask]

    if len(boxes) == 0:
        return np.array([]), np.array([]), np.array([])

    if class_agnostic or class_ids is None:
        # Class-agnostic NMS
        keep = nms(boxes, scores, iou_threshold)
        kept_boxes = boxes[keep]
        kept_scores = scores[keep]
        kept_class_ids = class_ids[keep] if class_ids is not None else np.zeros(len(keep))
    else:
        # Class-aware NMS (NMS per class)
        unique_classes = np.unique(class_ids)
        keep_list = []

        for cls in unique_classes:
            cls_mask = class_ids == cls
            cls_boxes = boxes[cls_mask]
            cls_scores = scores[cls_mask]
            cls_indices = np.where(cls_mask)[0]

            if len(cls_boxes) > 0:
                cls_keep = nms(cls_boxes, cls_scores, iou_threshold)
                keep_list.extend(cls_indices[cls_keep].tolist())

        keep = np.array(keep_list, dtype=np.int64)
        kept_boxes = boxes[keep]
        kept_scores = scores[keep]
        kept_class_ids = class_ids[keep]

    return kept_boxes, kept_scores, kept_class_ids


def clip_boxes(
    boxes: np.ndarray,
    shape: Tuple[int, int]
) -> np.ndarray:
    """
    Clip bounding boxes to image boundaries.

    Args:
        boxes: Array of boxes (N, 4) in format [x1, y1, x2, y2]
        shape: Image shape (height, width)

    Returns:
        Clipped boxes
    """
    boxes = boxes.copy()
    h, w = shape
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, w)
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, h)
    return boxes


def scale_boxes(
    boxes: np.ndarray,
    from_shape: Tuple[int, int],
    to_shape: Tuple[int, int]
) -> np.ndarray:
    """
    Scale bounding boxes from one image size to another.

    Args:
        boxes: Array of boxes (N, 4) in format [x1, y1, x2, y2]
        from_shape: Source image shape (height, width)
        to_shape: Target image shape (height, width)

    Returns:
        Scaled boxes
    """
    boxes = boxes.copy().astype(np.float32)

    scale_h = to_shape[0] / from_shape[0]
    scale_w = to_shape[1] / from_shape[1]

    boxes[:, [0, 2]] *= scale_w
    boxes[:, [1, 3]] *= scale_h

    return boxes


def box_area(boxes: np.ndarray) -> np.ndarray:
    """
    Calculate area of bounding boxes.

    Args:
        boxes: Array of boxes (N, 4) in format [x1, y1, x2, y2]

    Returns:
        Array of areas (N,)
    """
    return (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])


def box_center(boxes: np.ndarray) -> np.ndarray:
    """
    Calculate center points of bounding boxes.

    Args:
        boxes: Array of boxes (N, 4) in format [x1, y1, x2, y2]

    Returns:
        Array of center points (N, 2) as [cx, cy]
    """
    cx = (boxes[:, 0] + boxes[:, 2]) / 2
    cy = (boxes[:, 1] + boxes[:, 3]) / 2
    return np.stack([cx, cy], axis=1)


def box_wh(boxes: np.ndarray) -> np.ndarray:
    """
    Calculate width and height of bounding boxes.

    Args:
        boxes: Array of boxes (N, 4) in format [x1, y1, x2, y2]

    Returns:
        Array of (width, height) (N, 2)
    """
    w = boxes[:, 2] - boxes[:, 0]
    h = boxes[:, 3] - boxes[:, 1]
    return np.stack([w, h], axis=1)


def xyxy_to_xywh(boxes: np.ndarray) -> np.ndarray:
    """Convert boxes from [x1, y1, x2, y2] to [x, y, w, h] format."""
    boxes = boxes.copy()
    boxes[:, 2] = boxes[:, 2] - boxes[:, 0]  # width
    boxes[:, 3] = boxes[:, 3] - boxes[:, 1]  # height
    return boxes


def xywh_to_xyxy(boxes: np.ndarray) -> np.ndarray:
    """Convert boxes from [x, y, w, h] to [x1, y1, x2, y2] format."""
    boxes = boxes.copy()
    boxes[:, 2] = boxes[:, 0] + boxes[:, 2]  # x2
    boxes[:, 3] = boxes[:, 1] + boxes[:, 3]  # y2
    return boxes


def cxcywh_to_xyxy(boxes: np.ndarray) -> np.ndarray:
    """Convert boxes from [cx, cy, w, h] to [x1, y1, x2, y2] format."""
    boxes = boxes.copy()
    x1 = boxes[:, 0] - boxes[:, 2] / 2
    y1 = boxes[:, 1] - boxes[:, 3] / 2
    x2 = boxes[:, 0] + boxes[:, 2] / 2
    y2 = boxes[:, 1] + boxes[:, 3] / 2
    return np.stack([x1, y1, x2, y2], axis=1)


def xyxy_to_cxcywh(boxes: np.ndarray) -> np.ndarray:
    """Convert boxes from [x1, y1, x2, y2] to [cx, cy, w, h] format."""
    boxes = boxes.copy()
    cx = (boxes[:, 0] + boxes[:, 2]) / 2
    cy = (boxes[:, 1] + boxes[:, 3]) / 2
    w = boxes[:, 2] - boxes[:, 0]
    h = boxes[:, 3] - boxes[:, 1]
    return np.stack([cx, cy, w, h], axis=1)
