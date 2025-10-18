import time
import re
from typing import List, Dict, Optional, Callable
from PIL import Image, ImageEnhance, ImageFilter, ImageOps
import cv2
import numpy as np
import pytesseract

def normalize_coord(coord: int, max_val: int) -> int:
    """Normalize coordinate from 0-1000 scale to actual pixel value"""
    return int((coord / 1000) * max_val)

def crop_box(image: Image.Image, box: List[int]) -> Optional[Image.Image]:
    """Crop a box from the image using normalized coordinates"""
    try:
        w, h = image.size
        ymin = normalize_coord(box[0], h)
        xmin = normalize_coord(box[1], w)
        ymax = normalize_coord(box[2], h)
        xmax = normalize_coord(box[3], w)

        if xmax <= xmin or ymax <= ymin:
            return None

        xmin = max(0, min(xmin, w))
        ymin = max(0, min(ymin, h))
        xmax = max(0, min(xmax, w))
        ymax = max(0, min(ymax, h))

        return image.crop((xmin, ymin, xmax, ymax))
    except Exception as e:
        print(f"Crop error: {e}")
        return None

def safe_api_call(func: Callable, max_retries: int = 2, wait_func: Optional[Callable] = None) -> Optional[object]:
    """Safe API call with retry logic and rate limiting"""
    for attempt in range(max_retries):
        try:
            if wait_func:
                wait_func()
            return func()
        except Exception as e:
            error = str(e)
            print(f"API call attempt {attempt + 1} failed: {error}")

            if "429" in error or "quota" in error.lower() or "overloaded" in error.lower():
                wait_time = 60 * (attempt + 1)
                print(f"Rate limited or overloaded, waiting {wait_time}s...")
                time.sleep(wait_time)
            elif attempt == max_retries - 1:
                print(f"Max retries reached, giving up: {error}")
                return None
            else:
                time.sleep(5)
    return None

def preprocess_image_for_ocr(img: Image.Image) -> List[Image.Image]:
    """Create multiple preprocessed versions of image for better OCR"""
    versions = []

    try:
        versions.append(img)
        gray = img.convert('L')
        versions.append(gray)
        enhancer = ImageEnhance.Contrast(gray)
        high_contrast = enhancer.enhance(2.0)
        versions.append(high_contrast)
        very_high_contrast = enhancer.enhance(3.0)
        versions.append(very_high_contrast)
        sharpened = gray.filter(ImageFilter.SHARPEN)
        versions.append(sharpened)
        sharpened2 = gray.filter(ImageFilter.UnsharpMask(radius=2, percent=150, threshold=3))
        versions.append(sharpened2)
        brightness_enhancer = ImageEnhance.Brightness(gray)
        brightened = brightness_enhancer.enhance(1.5)
        versions.append(brightened)
        darkened = brightness_enhancer.enhance(0.7)
        versions.append(darkened)
        inverted = ImageOps.invert(gray)
        versions.append(inverted)
        img_array = np.array(gray)
        binary = cv2.adaptiveThreshold(
            img_array, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY, 11, 2
        )
        versions.append(Image.fromarray(binary))
        _, binary_otsu = cv2.threshold(
            img_array, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )
        versions.append(Image.fromarray(binary_otsu))

    except Exception as e:
        print(f"Preprocessing warning: {e}")
        versions = [img]

    return versions

def extract_text_with_ocr(img: Image.Image, aggressive: bool = True) -> str:
    """Extract text from image using OCR with multiple strategies"""
    try:
        w, h = img.size
        if w < 5 or h < 5:
            return ""

        all_results = []

        if w < 100 or h < 100:
            scale_factor = max(2, 100 / min(w, h))
            new_w = int(w * scale_factor)
            new_h = int(h * scale_factor)
            img = img.resize((new_w, new_h), Image.Resampling.LANCZOS)

        image_versions = preprocess_image_for_ocr(img) if aggressive else [img]
        psm_modes = [6, 7, 8, 13, 11, 4, 3, 12] if aggressive else [6, 7, 8]

        for img_version in image_versions:
            for psm in psm_modes:
                try:
                    config = f'--psm {psm} --oem 3 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789.,!?@#$%&*()-_=+[]{{}}|;:\"<>/\\ '
                    text = pytesseract.image_to_string(img_version, config=config).strip()
                    if text and len(text) > 0:
                        all_results.append(text)
                        if len(text) > 3 and not aggressive:
                            break
                except Exception:
                    continue
            if all_results and not aggressive:
                break

        if not all_results:
            for img_version in image_versions[:3]:
                try:
                    text = pytesseract.image_to_string(img_version, config='--psm 6 --oem 3').strip()
                    if text:
                        all_results.append(text)
                except Exception:
                    continue

        if all_results:
            best_result = max(all_results, key=len)
            return best_result

        try:
            return pytesseract.image_to_string(img).strip()
        except Exception:
            return ""

    except Exception as e:
        print(f"OCR error: {e}")
        return ""

def is_valid_text(text: str, min_length: int = 3) -> bool:
    """
    Validate if extracted text is meaningful and not gibberish
    
    Filters out:
    - Empty or very short strings
    - Strings with too many special characters
    - OCR noise and artifacts
    """
    if not text or not isinstance(text, str):
        return False
    
    text = text.strip()
    
    if len(text) < min_length:
        return False
    
    if len(text) > 10000:
        return False
    
    alphanumeric_count = sum(1 for c in text if c.isalnum())
    total_printable = sum(1 for c in text if c.isprintable() and not c.isspace())
    
    if total_printable == 0:
        return False
    
    alphanumeric_ratio = alphanumeric_count / len(text)
    
    if alphanumeric_ratio < 0.3:
        return False
    
    words = text.split()
    if len(words) == 0:
        return False
    
    avg_word_length = sum(len(w) for w in words) / len(words)
    if avg_word_length > 20:
        return False
    
    special_char_patterns = re.findall(r'[\\\/\{\}\[\]}{)(><\|\~\`\^]+', text)
    if len(special_char_patterns) > len(text) / 4:
        return False
    
    return True

def box_contains_box(outer_box: List[int], inner_box: List[int], threshold: float = 0.8) -> bool:
    """
    Check if inner_box is contained within outer_box
    
    Args:
        outer_box: [ymin, xmin, ymax, xmax] in 0-1000 scale
        inner_box: [ymin, xmin, ymax, xmax] in 0-1000 scale
        threshold: Minimum overlap ratio (0-1) to consider contained
    
    Returns:
        True if inner_box is mostly contained within outer_box
    """
    try:
        outer_ymin, outer_xmin, outer_ymax, outer_xmax = outer_box
        inner_ymin, inner_xmin, inner_ymax, inner_xmax = inner_box
        
        overlap_ymin = max(outer_ymin, inner_ymin)
        overlap_xmin = max(outer_xmin, inner_xmin)
        overlap_ymax = min(outer_ymax, inner_ymax)
        overlap_xmax = min(outer_xmax, inner_xmax)
        
        if overlap_ymax <= overlap_ymin or overlap_xmax <= overlap_xmin:
            return False
        
        overlap_area = (overlap_ymax - overlap_ymin) * (overlap_xmax - overlap_xmin)
        inner_area = (inner_ymax - inner_ymin) * (inner_xmax - inner_xmin)
        
        if inner_area == 0:
            return False
        
        overlap_ratio = overlap_area / inner_area
        
        return overlap_ratio >= threshold
        
    except Exception as e:
        print(f"Box containment check error: {e}")
        return False

def format_table(data: Dict) -> str:
    """Format table data into a markdown string for display"""
    try:
        headers = [str(h).strip() for h in data.get('headers', []) if h]
        raw_rows = data.get('rows', [])

        rows = []
        for row in raw_rows:
            cleaned_row = [str(c).strip() if c else "" for c in row]
            if any(cleaned_row):
                while len(cleaned_row) < len(headers):
                    cleaned_row.append("")
                rows.append(cleaned_row[:len(headers)])

        if not headers or not rows:
            return "❌ No valid table data found"

        markdown = "| " + " | ".join(headers) + " |\n"
        markdown += "| " + " | ".join(["---"] * len(headers)) + " |\n"
        for row in rows:
            markdown += "| " + " | ".join(row) + " |\n"

        return markdown + f"\n\n📊 {len(rows)} rows × {len(headers)} columns"

    except Exception as e:
        return f"❌ Table formatting error: {str(e)}"
