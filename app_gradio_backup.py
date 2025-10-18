"""
Smart Document Extractor - Interactive Edition with Clickable Regions
A comprehensive document processing system with interactive bounding boxes

New Features:
- Click on extracted text to highlight the region on the image
- Hover over image to see bounding box details
- Interactive annotation layer with region highlighting
"""

import gradio as gr
import os
import time
import json
import io
import traceback
import re
from typing import List, Dict, Optional, Callable, Tuple
from PIL import Image, ImageDraw, ImageFont, ImageEnhance, ImageFilter, ImageOps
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
    format_table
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
                    
                    if text:
                        region_result['extracted_text'] = text
                        region_result['extraction_method'] = 'OCR'
                        region_result['processing_status'] = 'success'
                        self.stats['text_extracted'] += 1
                        self.stats['regions_processed'] += 1
                        self.debug_print(f"Region {i+1}: ✅ Extracted: {len(text)} chars")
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

    def process_document(self, file_path: str) -> Tuple:
        """Process document and return results with enhanced debugging"""
        try:
            self.debug_logs = []
            self.stats = {k: 0 for k in self.stats}
            
            self.debug_print("="*60)
            self.debug_print("🚀 STARTING DOCUMENT PROCESSING")
            self.debug_print("="*60)

            # Read file
            with open(file_path, 'rb') as f:
                file_bytes = f.read()

            # Determine file type and convert
            if file_path.lower().endswith('.pdf'):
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
# GRADIO INTERFACE - INTERACTIVE VERSION
# ============================================================================

def create_interface():
    """Create interactive Gradio interface with clickable regions"""
    
    api_key = os.getenv("GEMINI_API_KEY")
    
    # State variables
    current_image = gr.State(None)
    current_regions = gr.State([])

    def process_file(file, api_key_input):
        """Process uploaded file"""
        if not api_key_input:
            return "❌ Please provide API key", gr.update(), "", None, [], gr.update(visible=False)
        if file is None:
            return "❌ Please upload a file", gr.update(), "", None, [], gr.update(visible=False)

        try:
            processor = DocumentProcessor(api_key=api_key_input, debug=True)
            result_text, annotated_img, debug_logs, orig_img, regions = processor.process_document(file.name)
            
            # Return the annotated image to display, and store originals in state
            return result_text, annotated_img, debug_logs, orig_img, regions, gr.update(visible=True)
        except Exception as e:
            return f"❌ Error: {str(e)}", gr.update(), f"Error: {str(e)}", None, [], gr.update(visible=False)

    def highlight_region(region_id, orig_img, regions):
        """Highlight specific region on image"""
        if orig_img is None or not regions:
            return gr.update()
        
        try:
            region_id = int(region_id) if region_id else None
            highlighted_img = draw_bounding_boxes(orig_img, regions, highlighted_region=region_id)
            return highlighted_img
        except Exception as e:
            print(f"Error highlighting region: {e}")
            return gr.update()
    
    with gr.Blocks(title="Interactive Document Extractor", theme=gr.themes.Soft(), css="""
        .region-btn {
            margin: 5px;
            padding: 10px 15px;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            border: none;
            border-radius: 8px;
            cursor: pointer;
            font-size: 14px;
            transition: all 0.3s ease;
        }
        .region-btn:hover {
            transform: translateY(-2px);
            box-shadow: 0 4px 12px rgba(0,0,0,0.2);
        }
        .region-container {
            display: grid;
            grid-template-columns: repeat(auto-fill, minmax(200px, 1fr));
            gap: 10px;
            margin: 15px 0;
        }
    """) as demo:
        gr.Markdown("# 🎯 Interactive Document Extractor")
        gr.Markdown("**Click on region buttons below to highlight them on the image!**")

        with gr.Row():
            with gr.Column(scale=1):
                api_key_input = gr.Textbox(
                    label="🔑 Gemini API Key",
                    placeholder="Enter API key",
                    type="password",
                    value=api_key or ""
                )
                file_input = gr.File(
                    label="📄 Upload Document",
                    file_types=[".pdf", ".png", ".jpg", ".jpeg"]
                )
                process_btn = gr.Button("🚀 Extract Content", variant="primary", size="lg")

            with gr.Column(scale=2):
                image_output = gr.Image(label="🖼️ Document with Bounding Boxes", type="pil")

        # Interactive region selector section
        with gr.Row(visible=False) as region_controls:
            with gr.Column():
                gr.Markdown("### 🎯 Select Region to Highlight")
                
                # Use a dropdown for region selection (more reliable than multiple buttons)
                region_dropdown = gr.Dropdown(
                    label="Select a region to highlight on the image",
                    choices=[],
                    value=None,
                    interactive=True
                )
                
                region_selector = gr.Slider(
                    label="Or use slider (0 = no highlight)",
                    minimum=0,
                    maximum=100,
                    step=1,
                    value=0,
                    interactive=True,
                    elem_id="region-slider"
                )

        with gr.Row():
            result_output = gr.Markdown(label="📄 Extracted Content")

        with gr.Accordion("🐛 Debug Logs", open=False):
            debug_output = gr.Textbox(label="Debug Information", lines=15)

        gr.Markdown("""
        ### 💡 How to Use:
        1. **Upload** your document (PDF or image)
        2. **Extract** - Click the button and wait
        3. **Interact** - Click on region buttons or use the slider to highlight regions
        4. **Verify** - Compare extracted text with highlighted regions on the image
        
        ### ✨ Interactive Features:
        - 🎯 **Click Region Buttons**: Click any region button to highlight it on the image
        - 📊 **Visual Verification**: See exactly where each extraction came from
        - 🔍 **Detailed Inspection**: Zoom in on specific regions
        - 📝 **Extract Tables & Text**: AI-powered extraction with OCR fallback
        """)

        # Event handlers
        def update_region_controls(regions):
            """Update dropdown choices and slider based on detected regions"""
            if not regions:
                return gr.update(choices=[], value=None), gr.update(maximum=1, value=0)
            
            # Create dropdown choices
            choices = []
            for region in regions:
                region_id = region.get('region_id', 0)
                label = region.get('label', f'Region {region_id}')
                is_table = region.get('is_table', False)
                icon = "📊" if is_table else "📝"
                choice_label = f"{icon} Region #{region_id}: {label[:40]}"
                choices.append((choice_label, region_id))
            
            return (
                gr.update(choices=choices, value=None),
                gr.update(maximum=len(regions), value=0)
            )

        def highlight_from_dropdown(dropdown_val, img, regs):
            """Highlight region from dropdown selection"""
            if dropdown_val is None or img is None:
                return gr.update()
            return highlight_region(dropdown_val, img, regs)

        process_btn.click(
            fn=process_file,
            inputs=[file_input, api_key_input],
            outputs=[result_output, image_output, debug_output, current_image, current_regions, region_controls]
        ).then(
            fn=update_region_controls,
            inputs=[current_regions],
            outputs=[region_dropdown, region_selector]
        )

        # Connect dropdown to highlight function
        region_dropdown.change(
            fn=highlight_from_dropdown,
            inputs=[region_dropdown, current_image, current_regions],
            outputs=[image_output]
        )

        # Connect slider to highlight function
        region_selector.change(
            fn=highlight_region,
            inputs=[region_selector, current_image, current_regions],
            outputs=[image_output]
        )

    return demo

# Launch the interface
if __name__ == "__main__":
    demo = create_interface()
    demo.launch(server_name="0.0.0.0", server_port=5000, share=False, debug=True)
