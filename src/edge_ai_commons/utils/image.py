"""
Image Utilities - Common image operations.

Provides:
- Image loading and saving
- Image encoding/decoding for streaming
- Color space conversions
"""

from pathlib import Path
from typing import Optional, Tuple, Union
import base64
import io

import cv2
import numpy as np


def load_image(
    path: Union[str, Path],
    color_mode: str = "bgr"
) -> Optional[np.ndarray]:
    """
    Load an image from file.

    Args:
        path: Path to image file
        color_mode: Color mode - "bgr", "rgb", or "gray"

    Returns:
        Image array or None if failed

    Example:
        >>> img = load_image("photo.jpg", color_mode="rgb")
        >>> print(img.shape)  # (height, width, 3)
    """
    path = Path(path)
    if not path.exists():
        return None

    # Load image
    if color_mode == "gray":
        img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    else:
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)

    if img is None:
        return None

    # Convert color space if needed
    if color_mode == "rgb" and len(img.shape) == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    return img


def save_image(
    image: np.ndarray,
    path: Union[str, Path],
    quality: int = 95
) -> bool:
    """
    Save an image to file.

    Args:
        image: Image array (BGR format for OpenCV)
        path: Output path
        quality: JPEG quality (1-100)

    Returns:
        True if successful

    Example:
        >>> save_image(img, "output.jpg", quality=90)
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    # Set encoding parameters
    ext = path.suffix.lower()
    if ext in [".jpg", ".jpeg"]:
        params = [cv2.IMWRITE_JPEG_QUALITY, quality]
    elif ext == ".png":
        params = [cv2.IMWRITE_PNG_COMPRESSION, 9 - (quality // 11)]
    elif ext == ".webp":
        params = [cv2.IMWRITE_WEBP_QUALITY, quality]
    else:
        params = []

    return cv2.imwrite(str(path), image, params)


def encode_image(
    image: np.ndarray,
    format: str = "jpeg",
    quality: int = 80
) -> bytes:
    """
    Encode image to bytes.

    Args:
        image: Image array
        format: Output format - "jpeg", "png", or "webp"
        quality: Encoding quality (1-100)

    Returns:
        Encoded image bytes

    Example:
        >>> img_bytes = encode_image(frame, format="jpeg", quality=80)
        >>> # Can be used for streaming or API responses
    """
    if format.lower() in ["jpg", "jpeg"]:
        ext = ".jpg"
        params = [cv2.IMWRITE_JPEG_QUALITY, quality]
    elif format.lower() == "png":
        ext = ".png"
        params = [cv2.IMWRITE_PNG_COMPRESSION, 9 - (quality // 11)]
    elif format.lower() == "webp":
        ext = ".webp"
        params = [cv2.IMWRITE_WEBP_QUALITY, quality]
    else:
        ext = ".jpg"
        params = [cv2.IMWRITE_JPEG_QUALITY, quality]

    _, encoded = cv2.imencode(ext, image, params)
    return encoded.tobytes()


def decode_image(
    data: bytes,
    color_mode: str = "bgr"
) -> Optional[np.ndarray]:
    """
    Decode image from bytes.

    Args:
        data: Image bytes
        color_mode: Color mode - "bgr", "rgb", or "gray"

    Returns:
        Image array or None if failed

    Example:
        >>> # Decode from API request
        >>> img = decode_image(request_bytes)
    """
    nparr = np.frombuffer(data, np.uint8)

    if color_mode == "gray":
        img = cv2.imdecode(nparr, cv2.IMREAD_GRAYSCALE)
    else:
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    if img is None:
        return None

    if color_mode == "rgb" and len(img.shape) == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    return img


def image_to_base64(
    image: np.ndarray,
    format: str = "jpeg",
    quality: int = 80
) -> str:
    """
    Convert image to base64 string.

    Args:
        image: Image array
        format: Image format
        quality: Encoding quality

    Returns:
        Base64 encoded string

    Example:
        >>> b64 = image_to_base64(frame)
        >>> # Use in JSON response or HTML img src
    """
    encoded = encode_image(image, format, quality)
    b64 = base64.b64encode(encoded).decode("utf-8")
    return b64


def base64_to_image(
    b64_string: str,
    color_mode: str = "bgr"
) -> Optional[np.ndarray]:
    """
    Convert base64 string to image.

    Args:
        b64_string: Base64 encoded image string
        color_mode: Color mode for output

    Returns:
        Image array or None if failed
    """
    try:
        data = base64.b64decode(b64_string)
        return decode_image(data, color_mode)
    except Exception:
        return None


def resize_image(
    image: np.ndarray,
    size: Tuple[int, int],
    keep_aspect: bool = True,
    pad_color: Tuple[int, int, int] = (114, 114, 114)
) -> np.ndarray:
    """
    Resize image with optional aspect ratio preservation.

    Args:
        image: Input image
        size: Target size (width, height)
        keep_aspect: Keep aspect ratio with padding
        pad_color: Padding color (BGR)

    Returns:
        Resized image
    """
    target_w, target_h = size
    h, w = image.shape[:2]

    if not keep_aspect:
        return cv2.resize(image, (target_w, target_h))

    # Calculate scale to fit within target
    scale = min(target_w / w, target_h / h)
    new_w = int(w * scale)
    new_h = int(h * scale)

    # Resize
    resized = cv2.resize(image, (new_w, new_h))

    # Create canvas with padding
    canvas = np.full((target_h, target_w, 3), pad_color, dtype=np.uint8)

    # Center the image
    x_offset = (target_w - new_w) // 2
    y_offset = (target_h - new_h) // 2
    canvas[y_offset:y_offset + new_h, x_offset:x_offset + new_w] = resized

    return canvas


def crop_image(
    image: np.ndarray,
    box: Tuple[int, int, int, int],
    padding: int = 0
) -> np.ndarray:
    """
    Crop a region from image.

    Args:
        image: Input image
        box: Region to crop (x1, y1, x2, y2)
        padding: Extra padding around the box

    Returns:
        Cropped image
    """
    h, w = image.shape[:2]
    x1, y1, x2, y2 = box

    # Apply padding
    x1 = max(0, x1 - padding)
    y1 = max(0, y1 - padding)
    x2 = min(w, x2 + padding)
    y2 = min(h, y2 + padding)

    return image[y1:y2, x1:x2].copy()


def bgr_to_rgb(image: np.ndarray) -> np.ndarray:
    """Convert BGR image to RGB."""
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def rgb_to_bgr(image: np.ndarray) -> np.ndarray:
    """Convert RGB image to BGR."""
    return cv2.cvtColor(image, cv2.COLOR_RGB2BGR)


def to_grayscale(image: np.ndarray) -> np.ndarray:
    """Convert image to grayscale."""
    if len(image.shape) == 2:
        return image
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
