import os
import base64
import hashlib
from io import BytesIO
from typing import Optional, Dict, Any, List
from PIL import Image

def validate_and_load_image(image_path: str) -> Optional[Image.Image]:
    """
    Validates that an image exists, is not corrupt, and loads it using PIL.
    Returns the PIL Image object if valid, else None.
    """
    if not os.path.exists(image_path):
        return None
    try:
        # Load and verify image integrity
        img = Image.open(image_path)
        img.verify()
        # Re-open because verify() closes the file pointer or invalidates the image object
        img = Image.open(image_path)
        # Force load the pixel data to ensure it's readable
        img.load()
        return img
    except Exception:
        return None

def resize_image_for_vlm(img: Image.Image, max_dim: int = 1024) -> Image.Image:
    """
    Resizes the image if any dimension exceeds max_dim, preserving the aspect ratio.
    Helps reduce API payload size and network latency.
    """
    w, h = img.size
    if w <= max_dim and h <= max_dim:
        return img
    
    if w > h:
        new_w = max_dim
        new_h = int(h * (max_dim / w))
    else:
        new_h = max_dim
        new_w = int(w * (max_dim / h))
        
    return img.resize((new_w, new_h), Image.Resampling.LANCZOS)

def encode_image_to_base64(image_path: str, max_dim: int = 1024) -> Optional[str]:
    """
    Loads, validates, resizes, and encodes an image into a base64 JPEG string.
    Returns the base64 string or None if loading/validation fails.
    """
    img = validate_and_load_image(image_path)
    if img is None:
        return None
    
    # Ensure image is in RGB mode for JPEG conversion
    if img.mode != 'RGB':
        img = img.convert('RGB')
        
    img = resize_image_for_vlm(img, max_dim)
    
    buffered = BytesIO()
    img.save(buffered, format="JPEG", quality=85)
    img_bytes = buffered.getvalue()
    
    return base64.b64encode(img_bytes).decode('utf-8')

def calculate_image_hash(image_path: str) -> Optional[str]:
    """
    Calculates MD5 hash of image pixels to detect identical duplicate files.
    """
    img = validate_and_load_image(image_path)
    if img is None:
        return None
    
    # Use pixel data to make hashing robust against slight compression differences or metadata
    try:
        # Resize to small thumbnail and convert to grayscale for perceptual hashing equivalent
        small_img = img.resize((32, 32), Image.Resampling.BILINEAR).convert('L')
        pixel_bytes = small_img.tobytes()
        return hashlib.md5(pixel_bytes).hexdigest()
    except Exception:
        # Fall back to file contents hash if pixel hashing fails
        try:
            with open(image_path, "rb") as f:
                return hashlib.md5(f.read()).hexdigest()
        except Exception:
            return None

def inspect_image_metadata(image_path: str) -> Dict[str, Any]:
    """
    Inspects image format and EXIF metadata to identify edit histories, software used,
    or anomalies that might flag an authenticity risk.
    """
    results = {
        "is_edited": False,
        "software": None,
        "format": None,
        "has_exif": False
    }
    
    img = validate_and_load_image(image_path)
    if img is None:
        return results
    
    results["format"] = img.format
    
    try:
        exif = img.getexif()
        if exif:
            results["has_exif"] = True
            # Check standard Software tag in EXIF (305 is Software tag ID)
            if 305 in exif:
                software = str(exif[305]).strip().lower()
                results["software"] = software
                # Check for editing software signatures
                edit_signatures = ["photoshop", "gimp", "lightroom", "canva", "snapseed", "picsart", "pixlr"]
                for sig in edit_signatures:
                    if sig in software:
                        results["is_edited"] = True
                        break
    except Exception:
        pass
        
    return results
