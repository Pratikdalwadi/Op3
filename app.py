"""
Smart Document Extractor - Interactive Streamlit Edition
A comprehensive document processing system with interactive bounding boxes

Features:
- Click on region selector to highlight regions on the image
- Interactive dropdown and slider for region selection
- Real-time visual feedback with bounding box overlays
"""

import streamlit as st
import os
import time
import json
import io
import traceback
from typing import List, Dict, Optional, Tuple
from PIL import Image, ImageDraw, ImageFont
from pdf2image import convert_from_bytes
from google import genai
from google.genai import types
import cv2
import numpy as np
import pytesseract

# Import utility functions
from utils import (
    normalize_coord, 
    crop_box, 
    safe_api_call, 
    preprocess_image_for_ocr, 
    extract_text_with_ocr, 
    format_table,
    is_valid_text,
    box_contains_box
)
from table_detector import TableDetector

# ============================================================================
# VISUALIZATION - INTERACTIVE VERSION
# ============================================================================

def draw_bounding_boxes(image: Image.Image, regions: List[Dict], highlighted_region: int = None) -> Image.Image:
    """Draw bounding boxes on image with optional highlighting"""
    img_copy = image.copy()
    draw = ImageDraw.Draw(img_copy, 'RGBA')

    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 20)
    except:
        font = ImageFont.load_default()

    colors = {
        'table': '#FF6B6B',
        'text': '#4ECDC4',
        'default': '#95E1D3',
        'highlight': '#FFD700'
    }

    w, h = image.size

    for idx, region in enumerate(regions):
        if 'box_2d' not in region:
            continue

        box = region['box_2d']
        region_id = region.get('region_id', idx + 1)

        try:
            if not isinstance(box, list) or len(box) != 4:
                continue

            ymin = normalize_coord(int(box[0]), h)
            xmin = normalize_coord(int(box[1]), w)
            ymax = normalize_coord(int(box[2]), h)
            xmax = normalize_coord(int(box[3]), w)

        except (ValueError, TypeError) as e:
            continue

        is_highlighted = (highlighted_region == region_id)
        is_table = region.get('is_table', False)
        
        if is_highlighted:
            # Draw semi-transparent highlight
            overlay = Image.new('RGBA', img_copy.size, (255, 215, 0, 0))
            overlay_draw = ImageDraw.Draw(overlay)
            overlay_draw.rectangle(
                [(xmin, ymin), (xmax, ymax)],
                fill=(255, 215, 0, 80)
            )
            img_copy = Image.alpha_composite(img_copy.convert('RGBA'), overlay).convert('RGB')
            draw = ImageDraw.Draw(img_copy, 'RGBA')
            color = colors['highlight']
            width = 5
        else:
            color = colors['table'] if is_table else colors['text']
            width = 3

        draw.rectangle(
            [(xmin, ymin), (xmax, ymax)],
            outline=color,
            width=width
        )

        label = f"#{region_id}"
        if region.get('label'):
            label += f" {region['label'][:20]}"

        # Draw label background
        text_bbox = draw.textbbox((xmin + 5, ymin + 5), label, font=font)
        draw.rectangle(text_bbox, fill=(0, 0, 0, 180))
        draw.text((xmin + 5, ymin + 5), label, fill=color, font=font)

    return img_copy

# ============================================================================
# DOCUMENT PROCESSOR - INTERACTIVE EDITION
# ============================================================================

class DocumentProcessor:
    def __init__(self, api_key: str, debug: bool = True):
        """Initialize the document processor with Robotics-ER"""
        self.client = genai.Client(api_key=api_key)
        self.debug = debug
        self.table_detector = TableDetector()
        
        # Try Robotics-ER model first, fallback to standard model
        self.model_robotics = "gemini-robotics-er-1.5-preview"
        self.model_robotics_fallback = "gemini-2.0-flash-exp"
        self.model_vision = "gemini-2.0-flash-exp"
        self.use_fallback_model = False
        
        self.min_delay = 2.0
        self.last_api_call = None

        self.stats = {
            'total_regions': 0,
            'regions_processed': 0,
            'tables_detected': 0,
            'tables_extracted': 0,
            'text_extracted': 0,
            'empty_regions': 0,
            'failed_extractions': 0
        }

        self.debug_logs = []

    def debug_print(self, msg: str):
        """Print debug message"""
        if self.debug:
            print(f"[DEBUG] {msg}")
            self.debug_logs.append(msg)

    def wait_for_rate_limit(self):
        """Wait for rate limit if needed"""
        if self.last_api_call:
            elapsed = time.time() - self.last_api_call
            if elapsed < self.min_delay:
                wait = self.min_delay - elapsed
                self.debug_print(f"⏳ Waiting {wait:.1f}s...")
                time.sleep(wait)
        self.last_api_call = time.time()

    def detect_regions_with_robotics_er(self, image: Image.Image) -> List[Dict]:
        """Detect all regions using Gemini Robotics-ER with fallback"""
        try:
            model_to_use = self.model_robotics_fallback if self.use_fallback_model else self.model_robotics
            self.debug_print(f"🤖 Detecting regions with {model_to_use}...")

            buf = io.BytesIO()
            image.save(buf, format='PNG')
            img_bytes = buf.getvalue()

            prompt = """Return bounding boxes as a JSON array with labels. Detect EVERY SINGLE piece of content in this document. Be extremely thorough and comprehensive.

CRITICAL REQUIREMENTS:
- Detect ALL text - every word, number, label, header, paragraph, caption, footnote, annotation
- Detect ALL tables - entire table structures as single regions
- Detect ALL visual elements - charts, diagrams, images with text
- DO NOT miss any text, no matter how small or isolated
- Group connected text into logical blocks, but if text is separated, create separate regions
- For scattered text elements (isolated words, labels), create individual bounding boxes

For tables: Detect the ENTIRE table structure as one region, not individual cells.
For text: Group connected paragraphs together, but capture isolated text separately.

Return ONLY valid JSON in this exact format (no markdown, no code blocks):
[{"box_2d": [ymin, xmin, ymax, xmax], "label": "descriptive label"}]

- Coordinates: 0-1000 normalized scale
- Label should describe the content type precisely: "table", "text paragraph", "header", "isolated number", "label", "caption", etc.
- Include EVERYTHING visible - be exhaustive
- Never skip small text elements
- Never return masks or code fencing
- Limit to 100 objects maximum (increase from 50 to catch more content)

The values in box_2d must only be integers.

REMEMBER: Your goal is to ensure NO TEXT is left undetected. Be thorough and comprehensive."""

            def call():
                config_params = {
                    'temperature': 0,
                    'max_output_tokens': 16384
                }
                
                # Add thinking config only for robotics-er model
                if not self.use_fallback_model:
                    config_params['thinking_config'] = types.ThinkingConfig(thinking_budget=10)
                
                return self.client.models.generate_content(
                    model=model_to_use,
                    contents=[
                        types.Part.from_bytes(data=img_bytes, mime_type='image/png'),
                        prompt
                    ],
                    config=types.GenerateContentConfig(**config_params)
                )

            response = safe_api_call(call, max_retries=3, wait_func=lambda: self.wait_for_rate_limit())

            # If robotics-er model fails, try fallback
            if (not response or not hasattr(response, 'text')) and not self.use_fallback_model:
                self.debug_print(f"⚠️ {self.model_robotics} failed, trying fallback model...")
                self.use_fallback_model = True
                return self.detect_regions_with_robotics_er(image)

            if not response or not hasattr(response, 'text'):
                self.debug_print("❌ No response from Gemini region detection")
                return []

            text = response.text.strip().replace('```json', '').replace('```', '').strip()
            start = text.find('[')
            end = text.rfind(']') + 1

            if start != -1 and end > start:
                json_str = text[start:end]
                detections = json.loads(json_str)
                self.debug_print(f"✅ Detected {len(detections)} regions")
                return detections
            else:
                self.debug_print("❌ Could not parse detection response")
                self.debug_print(f"Response preview: {text[:200]}")
                return []

        except json.JSONDecodeError as e:
            self.debug_print(f"❌ JSON parsing error: {str(e)}")
            return []
        except Exception as e:
            self.debug_print(f"❌ Detection error: {str(e)}")
            # Try fallback model if not already using it
            if not self.use_fallback_model:
                self.debug_print(f"⚠️ Trying fallback model due to error...")
                self.use_fallback_model = True
                return self.detect_regions_with_robotics_er(image)
            return []

    def extract_table_with_vision(self, img: Image.Image) -> Optional[Dict]:
        """Extract table data using Gemini Vision with comprehensive prompt"""
        try:
            buf = io.BytesIO()
            img.save(buf, format='PNG')
            img_bytes = buf.getvalue()

            prompt = """This image contains a TABLE. Extract ALL the data from it, maintaining the exact structure and format.

Return ONLY valid JSON in this exact format (no markdown, no code blocks):
{"headers": ["col1", "col2", "col3"], "rows": [["val1", "val2", "val3"], ["val4", "val5", "val6"]]}

Extract EVERY visible cell including headers. If there are no clear headers, infer or use the first row as headers.
Preserve formatting like bold, italics if possible in text. Merge cells if spanned.
Do not return anything other than the JSON object."""

            def call():
                return self.client.models.generate_content(
                    model=self.model_vision,
                    contents=[
                        types.Part.from_bytes(data=img_bytes, mime_type='image/png'),
                        prompt
                    ],
                    config=types.GenerateContentConfig(temperature=0, max_output_tokens=8192)
                )

            response = safe_api_call(call, max_retries=2, wait_func=lambda: self.wait_for_rate_limit())

            if response and hasattr(response, 'text'):
                text = response.text.replace('```json', '').replace('```', '').strip()
                start = text.find('{')
                end = text.rfind('}') + 1
                if start != -1 and end > start:
                    data = json.loads(text[start:end])
                    if data.get('headers') and data.get('rows'):
                        self.debug_print(f"  ✅ Extracted table with {len(data.get('rows', []))} rows")
                        return data
            return None

        except Exception as e:
            self.debug_print(f"  ⚠️ Table extraction error: {str(e)}")
            return None

    def deduplicate_regions(self, regions: List[Dict]) -> List[Dict]:
        """Remove text regions that are contained within table regions"""
        table_regions = [r for r in regions if r.get('is_table')]
        text_regions = [r for r in regions if not r.get('is_table')]
        
        if not table_regions:
            return regions
        
        deduplicated_text_regions = []
        removed_count = 0
        
        for text_region in text_regions:
            text_box = text_region.get('box_2d', [])
            is_contained = False
            
            # Check if this text region is contained in any table
            for table_region in table_regions:
                table_box = table_region.get('box_2d', [])
                if box_contains_box(table_box, text_box, threshold=0.7):
                    is_contained = True
                    removed_count += 1
                    self.debug_print(f"  🗑️ Removing text region #{text_region.get('region_id')} - contained in table #{table_region.get('region_id')}")
                    break
            
            if not is_contained:
                deduplicated_text_regions.append(text_region)
        
        if removed_count > 0:
            self.debug_print(f"\n✂️ Deduplication: Removed {removed_count} text region(s) contained within tables")
        
        return table_regions + deduplicated_text_regions

    def process_regions(self, image: Image.Image, detections: List[Dict]) -> List[Dict]:
        """Process all detected regions with Gemini Vision fallback for failed OCR"""
        results = []
        self.stats['total_regions'] = len(detections)
        
        # Sort regions by position (top to bottom, left to right)
        detections = sorted(detections, key=lambda d: (d['box_2d'][0], d['box_2d'][1]))

        for i, detection in enumerate(detections):
            region_result = {
                'region_id': i + 1,
                'box_2d': detection.get('box_2d', []),
                'label': detection.get('label', f'Region {i+1}'),
                'is_table': False,
                'extracted_text': '',
                'formatted_table': '',
                'table_data': {},
                'processing_status': 'pending',
                'extraction_method': 'Unknown'
            }

            try:
                cropped = crop_box(image, region_result['box_2d'])
                if not cropped:
                    region_result['extracted_text'] = '[Invalid region coordinates]'
                    region_result['processing_status'] = 'error - invalid box'
                    region_result['extraction_method'] = 'Skipped'
                    self.stats['failed_extractions'] += 1
                    self.debug_print(f"Region {i+1}: ❌ Invalid box coordinates")
                    results.append(region_result)
                    continue

                w, h = cropped.size
                self.debug_print(f"Region {i+1}: 📐 Size: {w}x{h}px | Label: {region_result['label']}")

                if w < 10 or h < 10:
                    region_result['extracted_text'] = '[Region too small]'
                    region_result['extraction_method'] = 'Skipped - too small'
                    region_result['processing_status'] = 'skipped - too small'
                    self.debug_print(f"Region {i+1}: ⚠️ Too small to process")
                    self.stats['empty_regions'] += 1
                    results.append(region_result)
                    continue

                # Check if region is a table (by label or CV detection)
                label_lower = region_result['label'].lower()
                is_table = (
                    'table' in label_lower or
                    'grid' in label_lower or
                    self.table_detector.looks_like_table(cropped)
                )

                if is_table:
                    self.stats['tables_detected'] += 1
                    self.debug_print(f"Region {i+1}: 📊 Table detected")
                    
                    table_data = self.extract_table_with_vision(cropped)
                    
                    if table_data:
                        formatted = format_table(table_data)
                        region_result['table_data'] = table_data
                        region_result['formatted_table'] = formatted
                        region_result['extracted_text'] = formatted
                        region_result['extraction_method'] = 'AI Vision Table Extraction'
                        region_result['processing_status'] = 'success'
                        self.stats['tables_extracted'] += 1
                        self.stats['regions_processed'] += 1
                    else:
                        # Fallback to OCR for tables
                        text = extract_text_with_ocr(cropped, aggressive=True)
                        region_result['extracted_text'] = text if text else '[No table data extracted]'
                        region_result['extraction_method'] = 'OCR Fallback'
                        region_result['processing_status'] = 'partial - AI failed, used OCR'
                        if text:
                            self.stats['text_extracted'] += 1
                            self.stats['regions_processed'] += 1
                        else:
                            self.stats['empty_regions'] += 1
                        self.debug_print(f"Region {i+1}: ⚠️ AI table extraction failed, fallback to OCR")
                    
                    region_result['is_table'] = True
                else:
                    # Text region processing
                    self.debug_print(f"Region {i+1}: 📝 Extracting text...")
                    text = extract_text_with_ocr(cropped, aggressive=True)
                    
                    # Validate extracted text quality
                    if text and is_valid_text(text, min_length=3):
                        region_result['extracted_text'] = text
                        region_result['extraction_method'] = 'OCR'
                        region_result['processing_status'] = 'success'
                        self.stats['text_extracted'] += 1
                        self.stats['regions_processed'] += 1
                        self.debug_print(f"Region {i+1}: ✅ Extracted: {len(text)} chars")
                    elif text and not is_valid_text(text, min_length=3):
                        # OCR returned text but it's gibberish
                        self.debug_print(f"Region {i+1}: ⚠️ OCR returned invalid/gibberish text, trying Vision fallback...")
                        # Try Gemini Vision as fallback for gibberish OCR
                        try:
                            buf = io.BytesIO()
                            cropped.save(buf, format='PNG')
                            img_bytes = buf.getvalue()

                            vision_prompt = "Extract ALL text from this image. Return only the text, nothing else."

                            def call():
                                return self.client.models.generate_content(
                                    model=self.model_vision,
                                    contents=[
                                        types.Part.from_bytes(data=img_bytes, mime_type='image/png'),
                                        vision_prompt
                                    ],
                                    config=types.GenerateContentConfig(
                                        temperature=0,
                                        max_output_tokens=4096
                                    )
                                )

                            response = safe_api_call(call, max_retries=1, wait_func=lambda: self.wait_for_rate_limit())

                            if response and hasattr(response, 'text') and response.text.strip() and is_valid_text(response.text.strip()):
                                text = response.text.strip()
                                region_result['extracted_text'] = text
                                region_result['extraction_method'] = 'Gemini Vision (OCR gibberish filtered)'
                                region_result['processing_status'] = 'success'
                                self.stats['text_extracted'] += 1
                                self.stats['regions_processed'] += 1
                                self.debug_print(f"Region {i+1}: ✅ Vision fallback extracted valid text: {len(text)} chars")
                            else:
                                region_result['extracted_text'] = '[No valid text found]'
                                region_result['extraction_method'] = 'OCR filtered (gibberish)'
                                region_result['processing_status'] = 'filtered'
                                self.stats['empty_regions'] += 1
                                self.debug_print(f"Region {i+1}: 🗑️ Filtered gibberish OCR result")
                        except Exception as vision_error:
                            self.debug_print(f"Region {i+1}: ⚠️ Vision fallback failed: {vision_error}")
                            region_result['extracted_text'] = '[No valid text found]'
                            region_result['extraction_method'] = 'OCR filtered (gibberish)'
                            region_result['processing_status'] = 'filtered'
                            self.stats['empty_regions'] += 1
                    else:
                        # Try Gemini Vision as fallback when OCR fails
                        self.debug_print(f"Region {i+1}: 🔄 OCR empty, trying Gemini Vision fallback...")
                        try:
                            buf = io.BytesIO()
                            cropped.save(buf, format='PNG')
                            img_bytes = buf.getvalue()

                            vision_prompt = "Extract ALL text from this image. Return only the text, nothing else."

                            def call():
                                return self.client.models.generate_content(
                                    model=self.model_vision,
                                    contents=[
                                        types.Part.from_bytes(data=img_bytes, mime_type='image/png'),
                                        vision_prompt
                                    ],
                                    config=types.GenerateContentConfig(
                                        temperature=0,
                                        max_output_tokens=4096
                                    )
                                )

                            response = safe_api_call(call, max_retries=1, wait_func=lambda: self.wait_for_rate_limit())

                            if response and hasattr(response, 'text') and response.text.strip():
                                text = response.text.strip()
                                region_result['extracted_text'] = text
                                region_result['extraction_method'] = 'Gemini Vision Fallback'
                                region_result['processing_status'] = 'success'
                                self.stats['text_extracted'] += 1
                                self.stats['regions_processed'] += 1
                                self.debug_print(f"Region {i+1}: ✅ Vision fallback extracted: {len(text)} chars")
                            else:
                                region_result['extracted_text'] = '[No text found in region]'
                                region_result['extraction_method'] = 'OCR + Vision (empty)'
                                region_result['processing_status'] = 'empty'
                                self.stats['empty_regions'] += 1
                                self.debug_print(f"Region {i+1}: ⚠️ No text found even with Vision fallback")
                        except Exception as vision_error:
                            self.debug_print(f"Region {i+1}: ⚠️ Vision fallback failed: {vision_error}")
                            region_result['extracted_text'] = '[No text found in region]'
                            region_result['extraction_method'] = 'OCR (empty)'
                            region_result['processing_status'] = 'empty'
                            self.stats['empty_regions'] += 1

            except Exception as e:
                error_msg = str(e)
                self.debug_print(f"Region {i+1}: ❌ ERROR: {error_msg}")
                region_result['extracted_text'] = f'[Error: {error_msg}]'
                region_result['extraction_method'] = 'Error'
                region_result['processing_status'] = f'error - {error_msg}'
                self.stats['failed_extractions'] += 1

            results.append(region_result)

        # Log summary
        self.debug_print(f"\n{'='*60}")
        self.debug_print(f"✅ PROCESSING COMPLETE")
        self.debug_print(f"Total regions: {self.stats['total_regions']}")
        self.debug_print(f"Successfully processed: {self.stats['regions_processed']}")
        self.debug_print(f"Tables detected: {self.stats['tables_detected']}")
        self.debug_print(f"Tables extracted: {self.stats['tables_extracted']}")
        self.debug_print(f"Text regions: {self.stats['text_extracted']}")
        self.debug_print(f"Empty regions: {self.stats['empty_regions']}")
        self.debug_print(f"Failed extractions: {self.stats['failed_extractions']}")
        self.debug_print(f"{'='*60}")

        return results

    def process_document(self, file_bytes: bytes, filename: str) -> Tuple:
        """Process document and return results with enhanced debugging"""
        try:
            self.debug_logs = []
            self.stats = {k: 0 for k in self.stats}
            
            self.debug_print("="*60)
            self.debug_print("🚀 STARTING DOCUMENT PROCESSING")
            self.debug_print("="*60)

            # Determine file type and convert
            if filename.lower().endswith('.pdf'):
                self.debug_print("📄 Converting PDF to images...")
                images = convert_from_bytes(file_bytes, dpi=200)
                if not images:
                    raise Exception("Failed to convert PDF to images")
                image = images[0]
                self.debug_print(f"✅ PDF converted, processing page 1 of {len(images)}")
            else:
                image = Image.open(io.BytesIO(file_bytes))
                self.debug_print("🖼️ Processing image file...")

            if image.mode != 'RGB':
                image = image.convert('RGB')

            self.debug_print(f"📐 Image size: {image.size[0]}x{image.size[1]} pixels")

            # Detect regions
            detections = self.detect_regions_with_robotics_er(image)
            if not detections:
                self.debug_print("❌ No regions detected in document")
                return "❌ No regions detected", None, "\n".join(self.debug_logs), None, []

            # Process regions (extract text/tables)
            self.debug_print(f"\n📊 Processing {len(detections)} detected regions...")
            regions = self.process_regions(image, detections)

            # Deduplicate: remove text regions inside tables
            self.debug_print("\n🔍 Checking for duplicate text regions in tables...")
            regions_before_dedup = len(regions)
            regions = self.deduplicate_regions(regions)
            
            # Re-assign region IDs after deduplication to maintain sequential numbering
            for idx, region in enumerate(regions):
                region['region_id'] = idx + 1
            
            # Update stats after deduplication
            regions_removed = regions_before_dedup - len(regions)
            if regions_removed > 0:
                self.debug_print(f"📊 Final region count: {len(regions)} (removed {regions_removed} duplicates)")
                # Update stats to reflect final state
                self.stats['total_regions'] = len(regions)

            # Create visualization
            self.debug_print("\n🎨 Creating visualization with bounding boxes...")
            annotated_image = draw_bounding_boxes(image, regions)

            # Format and return results
            return self.format_results(regions), annotated_image, "\n".join(self.debug_logs), image, regions

        except Exception as e:
            error_msg = f"❌ Error: {str(e)}\n\n{traceback.format_exc()}"
            self.debug_print(f"❌ FATAL ERROR: {str(e)}")
            return error_msg, None, "\n".join(self.debug_logs), None, []

    def format_results(self, regions: List[Dict]) -> str:
        """Format extraction results with model information"""
        result = f"# 📄 Extraction Results\n\n"
        
        # Model info
        model_used = self.model_robotics_fallback if self.use_fallback_model else self.model_robotics
        result += f"**Model Info:**\n"
        result += f"- 🤖 Bounding Box Detection: {model_used}\n"
        result += f"- 🧠 Text/Table Extraction: {self.model_vision}\n\n"
        
        # Statistics
        result += f"**Statistics:**\n"
        result += f"- Total Regions: {self.stats['total_regions']}\n"
        result += f"- Successfully Processed: {self.stats['regions_processed']}\n"
        result += f"- Tables Found: {self.stats['tables_detected']}\n"
        result += f"- Tables Extracted: {self.stats['tables_extracted']}\n"
        result += f"- Text Regions: {self.stats['text_extracted']}\n"
        result += f"- Empty/Failed: {self.stats['empty_regions'] + self.stats['failed_extractions']}\n\n"
        
        result += "---\n\n"

        # Tables
        table_count = 0
        for region in regions:
            if region.get('is_table'):
                table_count += 1
                result += f"## 📊 Table {table_count} (Region #{region['region_id']})\n\n"
                result += f"**Method:** {region.get('extraction_method', 'Unknown')}\n\n"
                result += region.get('formatted_table', '') + "\n\n---\n\n"

        # Text regions
        text_count = 0
        for region in regions:
            if not region.get('is_table') and region.get('extracted_text') and '[' not in region['extracted_text']:
                text_count += 1
                result += f"## 📝 Text Region {text_count} (Region #{region['region_id']})\n\n"
                result += f"**Method:** {region.get('extraction_method', 'Unknown')}\n\n"
                result += f"```\n{region['extracted_text']}\n```\n\n---\n\n"

        return result

# ============================================================================
# STREAMLIT INTERFACE - INTERACTIVE VERSION
# ============================================================================

def main():
    """Create interactive Streamlit interface with clickable regions"""
    
    # Page config
    st.set_page_config(
        page_title="Interactive Document Extractor",
        page_icon="🎯",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    # Custom CSS for better styling and scroll behavior
    st.markdown("""
        <style>
        .stButton>button {
            width: 100%;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            border: none;
            padding: 0.5rem 1rem;
            font-size: 16px;
            border-radius: 8px;
            transition: all 0.3s ease;
        }
        .stButton>button:hover {
            transform: translateY(-2px);
            box-shadow: 0 4px 12px rgba(0,0,0,0.2);
        }
        #image-anchor {
            scroll-margin-top: 20px;
        }
        </style>
    """, unsafe_allow_html=True)
    
    # Initialize session state
    if 'original_image' not in st.session_state:
        st.session_state.original_image = None
    if 'regions' not in st.session_state:
        st.session_state.regions = []
    if 'processed' not in st.session_state:
        st.session_state.processed = False
    if 'highlighted_region' not in st.session_state:
        st.session_state.highlighted_region = 0
    
    # Title and description
    st.title("🎯 Interactive Document Extractor")
    st.markdown("**Upload a document and click on regions to highlight them on the image!**")
    
    # Sidebar for inputs
    with st.sidebar:
        st.header("⚙️ Configuration")
        
        # API Key input
        api_key_default = os.getenv("GEMINI_API_KEY", "")
        api_key = st.text_input(
            "🔑 Gemini API Key",
            value=api_key_default,
            type="password",
            help="Enter your Google Gemini API key"
        )
        
        # File upload
        uploaded_file = st.file_uploader(
            "📄 Upload Document",
            type=["pdf", "png", "jpg", "jpeg"],
            help="Upload a PDF or image file"
        )
        
        # Process button
        process_btn = st.button("🚀 Extract Content", type="primary")
        
        st.markdown("---")
        st.markdown("""
        ### 💡 How to Use:
        1. **Upload** your document (PDF or image)
        2. **Extract** - Click the button and wait
        3. **Interact** - Click on any extracted text region to highlight it on the image
        4. **Verify** - Compare extracted text with highlighted regions
        
        ### ✨ Interactive Features:
        - 🎯 **Click to Highlight**: Click any region to see its location
        - 📊 **Visual Verification**: See extraction sources
        - 🔍 **Detailed Inspection**: Zoom in on regions
        - 📝 **AI Extraction**: Tables & text with OCR fallback
        """)
    
    # Main content area
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("🖼️ Document with Bounding Boxes")
        image_placeholder = st.empty()
        
    with col2:
        st.subheader("🎯 Region Controls")
        region_controls_placeholder = st.empty()
    
    # Process document when button is clicked
    if process_btn:
        if not api_key:
            st.error("❌ Please provide an API key")
        elif uploaded_file is None:
            st.error("❌ Please upload a file")
        else:
            with st.spinner("🔄 Processing document... This may take a moment."):
                try:
                    # Read file
                    file_bytes = uploaded_file.read()
                    
                    # Process document
                    processor = DocumentProcessor(api_key=api_key, debug=True)
                    result_text, annotated_img, debug_logs, orig_img, regions = processor.process_document(
                        file_bytes, uploaded_file.name
                    )
                    
                    # Store in session state
                    st.session_state.original_image = orig_img
                    st.session_state.regions = regions
                    st.session_state.processed = True
                    st.session_state.result_text = result_text
                    st.session_state.debug_logs = debug_logs
                    st.session_state.annotated_image = annotated_img
                    st.session_state.highlighted_region = 0
                    
                    st.success("✅ Processing complete!")
                    
                except Exception as e:
                    st.error(f"❌ Error: {str(e)}")
                    st.exception(e)
    
    # Display results if processed
    if st.session_state.processed and st.session_state.original_image is not None:
        # Add HTML anchor for scrolling
        st.markdown('<div id="image-anchor"></div>', unsafe_allow_html=True)
        
        # Add JavaScript to scroll to image when highlighting changes
        if st.session_state.highlighted_region > 0:
            st.markdown("""
                <script>
                    const imageAnchor = document.getElementById('image-anchor');
                    if (imageAnchor) {
                        imageAnchor.scrollIntoView({ behavior: 'smooth', block: 'start' });
                    }
                </script>
            """, unsafe_allow_html=True)
        
        # Display image with current highlighting
        with col1:
            if st.session_state.highlighted_region > 0:
                highlighted_img = draw_bounding_boxes(
                    st.session_state.original_image,
                    st.session_state.regions,
                    highlighted_region=st.session_state.highlighted_region
                )
                st.caption(f"🎯 Highlighting Region #{st.session_state.highlighted_region}")
                image_placeholder.image(highlighted_img, use_container_width=True)
            else:
                image_placeholder.image(st.session_state.annotated_image, use_container_width=True)
        
        # Region controls - just show currently highlighted
        with col2:
            if st.session_state.regions:
                if st.session_state.highlighted_region > 0:
                    current_region = next(
                        (r for r in st.session_state.regions if r.get('region_id') == st.session_state.highlighted_region),
                        None
                    )
                    if current_region:
                        st.info(f"**Currently Viewing:**\nRegion #{st.session_state.highlighted_region}")
                        if st.button("🔄 Clear Highlight", key="clear_highlight"):
                            st.session_state.highlighted_region = 0
                            st.rerun()
                else:
                    st.info("👆 Click on any region below to highlight it on the image")
        
        # Display extracted content with clickable regions
        st.markdown("---")
        st.subheader("📄 Extracted Content - Click to Highlight")
        
        # Display statistics
        if st.session_state.regions:
            model_used = "gemini-2.0-flash-exp"
            stats = {
                'total_regions': len(st.session_state.regions),
                'regions_processed': len([r for r in st.session_state.regions if r.get('processing_status') == 'success']),
                'tables_detected': len([r for r in st.session_state.regions if r.get('is_table')]),
                'text_extracted': len([r for r in st.session_state.regions if not r.get('is_table') and r.get('extracted_text') and '[' not in r.get('extracted_text', '')]),
            }
            
            st.markdown(f"""
**Model Info:**
- 🤖 Bounding Box Detection: {model_used}
- 🧠 Text/Table Extraction: {model_used}

**Statistics:**
- Total Regions: {stats['total_regions']}
- Successfully Processed: {stats['regions_processed']}
- Tables Found: {stats['tables_detected']}
- Text Regions: {stats['text_extracted']}

---
""")
            
            # Display tables first
            table_count = 0
            for region in st.session_state.regions:
                if region.get('is_table'):
                    table_count += 1
                    region_id = region.get('region_id')
                    
                    # Create a clickable container for the table
                    with st.container():
                        cols = st.columns([4, 1])
                        with cols[0]:
                            st.markdown(f"### 📊 Table {table_count} (Region #{region_id})")
                        with cols[1]:
                            if st.button(f"📍 Show", key=f"table_{region_id}", use_container_width=True):
                                st.session_state.highlighted_region = region_id
                                st.rerun()
                        
                        st.markdown(f"**Method:** {region.get('extraction_method', 'Unknown')}")
                        st.markdown(region.get('formatted_table', ''))
                        st.markdown("---")
            
            # Display text regions
            text_count = 0
            for region in st.session_state.regions:
                if not region.get('is_table') and region.get('extracted_text') and '[' not in region.get('extracted_text', ''):
                    text_count += 1
                    region_id = region.get('region_id')
                    
                    # Create a clickable container for the text
                    with st.container():
                        cols = st.columns([4, 1])
                        with cols[0]:
                            st.markdown(f"### 📝 Text Region {text_count} (Region #{region_id})")
                        with cols[1]:
                            if st.button(f"📍 Show", key=f"text_{region_id}", use_container_width=True):
                                st.session_state.highlighted_region = region_id
                                st.rerun()
                        
                        st.markdown(f"**Method:** {region.get('extraction_method', 'Unknown')}")
                        st.code(region.get('extracted_text', ''), language=None)
                        st.markdown("---")
        
        # Debug logs in expander
        with st.expander("🐛 Debug Logs", expanded=False):
            st.text(st.session_state.debug_logs)
    
    elif not st.session_state.processed:
        # Show placeholder message
        with col1:
            image_placeholder.info("👆 Upload a document and click 'Extract Content' to begin")
        with col2:
            region_controls_placeholder.info("Region controls will appear here after processing")

# Launch the interface
if __name__ == "__main__":
    main()
