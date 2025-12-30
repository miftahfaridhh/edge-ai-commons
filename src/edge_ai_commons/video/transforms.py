"""
Image Transforms - Common image preprocessing functions for inference.

Provides optimized transforms for Edge AI inference pipelines.
"""

from typing import Tuple, Optional
import numpy as np
import cv2


def resize_with_letterbox(
    image: np.ndarray,
    target_size: Tuple[int, int],
    color: Tuple[int, int, int] = (114, 114, 114),
    auto: bool = False,
    scale_fill: bool = False,
    scaleup: bool = True,
    stride: int = 32
) -> Tuple[np.ndarray, float, Tuple[int, int]]:
    """
    Resize image with letterbox padding (maintains aspect ratio).

    This is the standard preprocessing for YOLO models.

    Args:
        image: Input image (H, W, C)
        target_size: Target size (height, width)
        color: Padding color (BGR)
        auto: Auto-compute minimum rectangle
        scale_fill: Stretch to fill (no padding)
        scaleup: Allow scaling up (if False, only scale down)
        stride: Stride for auto padding alignment

    Returns:
        Tuple of (resized_image, scale_ratio, (pad_width, pad_height))

    Example:
        >>> img = cv2.imread("image.jpg")
        >>> resized, ratio, pad = resize_with_letterbox(img, (640, 640))
    """
    shape = image.shape[:2]  # current shape [height, width]
    target_h, target_w = target_size

    # Scale ratio (new / old)
    r = min(target_h / shape[0], target_w / shape[1])
    if not scaleup:  # only scale down, do not scale up (for better val mAP)
        r = min(r, 1.0)

    # Compute padding
    ratio = r, r  # width, height ratios
    new_unpad = int(round(shape[1] * r)), int(round(shape[0] * r))
    dw, dh = target_w - new_unpad[0], target_h - new_unpad[1]  # wh padding

    if auto:  # minimum rectangle
        dw, dh = np.mod(dw, stride), np.mod(dh, stride)  # wh padding
    elif scale_fill:  # stretch
        dw, dh = 0.0, 0.0
        new_unpad = (target_w, target_h)
        ratio = target_w / shape[1], target_h / shape[0]  # width, height ratios

    dw /= 2  # divide padding into 2 sides
    dh /= 2

    if shape[::-1] != new_unpad:  # resize
        image = cv2.resize(image, new_unpad, interpolation=cv2.INTER_LINEAR)

    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))

    image = cv2.copyMakeBorder(
        image, top, bottom, left, right,
        cv2.BORDER_CONSTANT, value=color
    )

    return image, r, (dw, dh)


def resize_with_pad(
    image: np.ndarray,
    target_size: Tuple[int, int],
    pad_color: Tuple[int, int, int] = (0, 0, 0),
    interpolation: int = cv2.INTER_LINEAR
) -> Tuple[np.ndarray, dict]:
    """
    Resize image with center padding to target size.

    Args:
        image: Input image (H, W, C)
        target_size: Target size (height, width)
        pad_color: Padding color (BGR)
        interpolation: OpenCV interpolation method

    Returns:
        Tuple of (padded_image, transform_info)
        transform_info contains: scale, pad_left, pad_top, original_size

    Example:
        >>> img = cv2.imread("image.jpg")
        >>> padded, info = resize_with_pad(img, (640, 640))
        >>> # Later, to convert coordinates back:
        >>> x_original = (x_padded - info['pad_left']) / info['scale']
    """
    h, w = image.shape[:2]
    target_h, target_w = target_size

    # Calculate scale
    scale = min(target_w / w, target_h / h)
    new_w = int(w * scale)
    new_h = int(h * scale)

    # Resize
    resized = cv2.resize(image, (new_w, new_h), interpolation=interpolation)

    # Calculate padding
    pad_left = (target_w - new_w) // 2
    pad_top = (target_h - new_h) // 2
    pad_right = target_w - new_w - pad_left
    pad_bottom = target_h - new_h - pad_top

    # Add padding
    padded = cv2.copyMakeBorder(
        resized,
        pad_top, pad_bottom, pad_left, pad_right,
        cv2.BORDER_CONSTANT,
        value=pad_color
    )

    transform_info = {
        'scale': scale,
        'pad_left': pad_left,
        'pad_top': pad_top,
        'original_size': (h, w),
        'new_size': (new_h, new_w)
    }

    return padded, transform_info


def normalize_image(
    image: np.ndarray,
    mean: Tuple[float, float, float] = (0.485, 0.456, 0.406),
    std: Tuple[float, float, float] = (0.229, 0.224, 0.225)
) -> np.ndarray:
    """
    Normalize image with mean and std (ImageNet defaults).

    Args:
        image: Input image (H, W, C) with values in [0, 255]
        mean: Channel means (RGB)
        std: Channel stds (RGB)

    Returns:
        Normalized image as float32

    Example:
        >>> img = cv2.imread("image.jpg")
        >>> img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        >>> normalized = normalize_image(img_rgb)
    """
    image = image.astype(np.float32) / 255.0
    mean = np.array(mean, dtype=np.float32)
    std = np.array(std, dtype=np.float32)
    return (image - mean) / std


def preprocess_for_yolo(
    image: np.ndarray,
    target_size: Tuple[int, int] = (640, 640),
    normalize: bool = True
) -> Tuple[np.ndarray, dict]:
    """
    Complete preprocessing pipeline for YOLO models.

    Args:
        image: Input image (H, W, C) in BGR format
        target_size: Target size (height, width)
        normalize: Whether to normalize to [0, 1]

    Returns:
        Tuple of (preprocessed_tensor, transform_info)
        preprocessed_tensor shape: (1, 3, H, W)
    """
    # Letterbox resize
    resized, ratio, (dw, dh) = resize_with_letterbox(image, target_size)

    # BGR to RGB
    resized = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)

    # Normalize to [0, 1]
    if normalize:
        resized = resized.astype(np.float32) / 255.0

    # HWC to CHW
    resized = resized.transpose(2, 0, 1)

    # Add batch dimension
    resized = np.expand_dims(resized, 0)

    # Ensure contiguous
    resized = np.ascontiguousarray(resized)

    transform_info = {
        'ratio': ratio,
        'pad': (dw, dh),
        'original_size': image.shape[:2]
    }

    return resized, transform_info


def preprocess_for_classification(
    image: np.ndarray,
    target_size: Tuple[int, int] = (224, 224),
    mean: Tuple[float, float, float] = (0.485, 0.456, 0.406),
    std: Tuple[float, float, float] = (0.229, 0.224, 0.225)
) -> np.ndarray:
    """
    Complete preprocessing pipeline for classification models.

    Args:
        image: Input image (H, W, C) in BGR format
        target_size: Target size (height, width)
        mean: Normalization mean (RGB)
        std: Normalization std (RGB)

    Returns:
        Preprocessed tensor shape: (1, 3, H, W)
    """
    # Resize
    resized = cv2.resize(image, (target_size[1], target_size[0]))

    # BGR to RGB
    resized = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)

    # Normalize
    normalized = normalize_image(resized, mean, std)

    # HWC to CHW
    transposed = normalized.transpose(2, 0, 1)

    # Add batch dimension
    batched = np.expand_dims(transposed, 0)

    return np.ascontiguousarray(batched.astype(np.float32))


def scale_boxes(
    boxes: np.ndarray,
    from_size: Tuple[int, int],
    to_size: Tuple[int, int],
    pad: Optional[Tuple[float, float]] = None,
    ratio: Optional[float] = None
) -> np.ndarray:
    """
    Scale bounding boxes from one size to another.

    Args:
        boxes: Boxes array (N, 4) in format [x1, y1, x2, y2]
        from_size: Source size (height, width)
        to_size: Target size (height, width)
        pad: Padding (dw, dh) if letterbox was used
        ratio: Scale ratio if letterbox was used

    Returns:
        Scaled boxes array
    """
    boxes = boxes.copy()

    if pad is not None and ratio is not None:
        # Undo letterbox padding
        dw, dh = pad
        boxes[:, [0, 2]] -= dw  # x
        boxes[:, [1, 3]] -= dh  # y
        boxes /= ratio
    else:
        # Simple scale
        scale_y = to_size[0] / from_size[0]
        scale_x = to_size[1] / from_size[1]
        boxes[:, [0, 2]] *= scale_x
        boxes[:, [1, 3]] *= scale_y

    return boxes


def clip_boxes(
    boxes: np.ndarray,
    image_size: Tuple[int, int]
) -> np.ndarray:
    """
    Clip bounding boxes to image boundaries.

    Args:
        boxes: Boxes array (N, 4) in format [x1, y1, x2, y2]
        image_size: Image size (height, width)

    Returns:
        Clipped boxes array
    """
    boxes = boxes.copy()
    h, w = image_size
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, w)
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, h)
    return boxes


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
