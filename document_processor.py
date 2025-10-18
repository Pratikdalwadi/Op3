import os
import time
import json
import io
import traceback
from typing import List, Dict, Optional, Callable
from PIL import Image
from pdf2image import convert_from_bytes
from google import genai
from google.genai import types
from utils import safe_api_call, extract_text_with_ocr, crop_box
from table_detector import TableDetector
from visualizer import Visualizer

class DocumentProcessor:
    """Main document processing class with AI and OCR capabilities"""
    
    def __init__(self):
        # Initialize Gemini client
        self.gemini_api_key = os.getenv("GEMINI_API_KEY", "")
        if self.gemini_api_key:
            self.client = genai.Client(api_key=self.gemini_api_key)
        else:
            self.client = None
        
        # Initialize components
        self.table_detector = TableDetector()
        self.visualizer = Visualizer()
        
        # Rate limiting
        self.last_api_call = 0
        self.min_api_interval = 1.0
    
    def rate_limit_wait(self):
        """Ensure minimum time between API calls"""
        elapsed = time.time() - self.last_api_call
        if elapsed < self.min_api_interval:
            time.sleep(self.min_api_interval - elapsed)
        self.last_api_call = time.time()
    
    def process_document(self, file_bytes: bytes, filename: str, use_ai: bool = True, aggressive_ocr: bool = False, page_num: int = 0) -> Optional[Dict]:
        """Process a document and extract text/tables with bounding boxes"""
        try:
            # Convert to images
            images = self._convert_to_images(file_bytes, filename)
            if not images:
                return None
            
            # Process specific page or first page
            if page_num < len(images):
                image = images[page_num]
            else:
                image = images[0]
            
            # Process the image
            regions = []
            
            if use_ai and self.client:
                # Try AI-powered extraction first
                regions = self._extract_with_ai(image)
            
            # If AI fails or not available, use OCR fallback
            if not regions:
                regions = self._extract_with_ocr(image, aggressive_ocr)
            
            # Enhance with computer vision table detection
            regions = self._enhance_with_cv_detection(image, regions)
            
            return {
                'image': image,
                'regions': regions,
                'total_pages': len(images),
                'current_page': page_num,
                'processing_method': 'AI' if (use_ai and self.client and regions) else 'OCR'
            }
            
        except Exception as e:
            print(f"Document processing error: {e}")
            traceback.print_exc()
            return None
    
    def _convert_to_images(self, file_bytes: bytes, filename: str) -> List[Image.Image]:
        """Convert uploaded file to PIL Images"""
        try:
            if filename.lower().endswith('.pdf'):
                # Convert PDF to images
                images = convert_from_bytes(file_bytes, dpi=200, first_page=1, last_page=10)
                return images
            else:
                # Load as image
                image = Image.open(io.BytesIO(file_bytes))
                if image.mode != 'RGB':
                    image = image.convert('RGB')
                return [image]
        except Exception as e:
            print(f"File conversion error: {e}")
            return []
    
    def _extract_with_ai(self, image: Image.Image) -> List[Dict]:
        """Extract text and tables using Gemini AI"""
        try:
            if not self.client:
                return []
            
            # Convert image to bytes
            img_byte_arr = io.BytesIO()
            image.save(img_byte_arr, format='PNG')
            img_bytes = img_byte_arr.getvalue()
            
            # Prepare prompt for document analysis
            prompt = """
            Analyze this document image and extract all text content with their bounding boxes.
            For each text region or table, provide:
            1. The text content
            2. Bounding box coordinates in format [ymin, xmin, ymax, xmax] normalized to 0-1000 scale
            3. Whether it's a table or regular text
            4. A descriptive label
            
            Return the results in JSON format:
            {
                "regions": [
                    {
                        "region_id": 1,
                        "text": "extracted text",
                        "box_2d": [ymin, xmin, ymax, xmax],
                        "is_table": false,
                        "label": "description",
                        "confidence": 0.95
                    }
                ]
            }
            
            Ensure coordinates are integers between 0-1000.
            """
            
            def api_call():
                response = self.client.models.generate_content(
                    model="gemini-2.5-flash",
                    contents=[
                        types.Part.from_bytes(data=img_bytes, mime_type="image/png"),
                        prompt
                    ],
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json"
                    )
                )
                return response
            
            # Make API call with retry logic
            response = safe_api_call(api_call, wait_func=self.rate_limit_wait)
            
            if response and response.text:
                result = json.loads(response.text)
                regions = result.get('regions', [])
                
                # Process and validate regions
                processed_regions = []
                for i, region in enumerate(regions):
                    try:
                        # Validate required fields
                        if not all(key in region for key in ['text', 'box_2d']):
                            continue
                        
                        # Ensure region_id
                        if 'region_id' not in region:
                            region['region_id'] = i + 1
                        
                        # Validate box coordinates
                        box = region['box_2d']
                        if not isinstance(box, list) or len(box) != 4:
                            continue
                        
                        # Ensure all coordinates are within bounds
                        box = [max(0, min(1000, int(coord))) for coord in box]
                        region['box_2d'] = box
                        
                        # Extract OCR text from the region for verification
                        cropped = crop_box(image, box)
                        if cropped:
                            ocr_text = extract_text_with_ocr(cropped)
                            if ocr_text and len(ocr_text.strip()) > len(region['text'].strip()):
                                region['text'] = ocr_text
                        
                        processed_regions.append(region)
                        
                    except Exception as e:
                        print(f"Region processing error: {e}")
                        continue
                
                return processed_regions
                
        except Exception as e:
            print(f"AI extraction error: {e}")
        
        return []
    
    def _extract_with_ocr(self, image: Image.Image, aggressive: bool = False) -> List[Dict]:
        """Extract text using OCR as fallback"""
        try:
            # Simple full-image OCR extraction
            text = extract_text_with_ocr(image, aggressive)
            
            if text.strip():
                w, h = image.size
                return [{
                    'region_id': 1,
                    'text': text,
                    'box_2d': [0, 0, 1000, 1000],  # Full image
                    'is_table': False,
                    'label': 'OCR Extracted Text',
                    'confidence': 0.8
                }]
            
        except Exception as e:
            print(f"OCR extraction error: {e}")
        
        return []
    
    def _enhance_with_cv_detection(self, image: Image.Image, regions: List[Dict]) -> List[Dict]:
        """Enhance regions with computer vision table detection"""
        try:
            enhanced_regions = []
            
            for region in regions:
                enhanced_region = region.copy()
                
                # Check if region contains a table
                if 'box_2d' in region:
                    cropped = crop_box(image, region['box_2d'])
                    if cropped and self.table_detector.looks_like_table(cropped):
                        enhanced_region['is_table'] = True
                        enhanced_region['label'] = 'Detected Table'
                        
                        # Try to extract table structure
                        table_data = self._extract_table_data(cropped)
                        if table_data:
                            enhanced_region['table_data'] = table_data
                
                enhanced_regions.append(enhanced_region)
            
            return enhanced_regions
            
        except Exception as e:
            print(f"CV enhancement error: {e}")
            return regions
    
    def _extract_table_data(self, image: Image.Image) -> Optional[Dict]:
        """Extract structured table data from image"""
        try:
            # Simple table extraction - extract text and try to parse structure
            text = extract_text_with_ocr(image, aggressive=True)
            
            if not text:
                return None
            
            # Basic table parsing
            lines = [line.strip() for line in text.split('\n') if line.strip()]
            
            if len(lines) < 2:
                return None
            
            # Assume first line is headers
            headers = [h.strip() for h in lines[0].split() if h.strip()]
            
            # Parse remaining lines as rows
            rows = []
            for line in lines[1:]:
                row = [cell.strip() for cell in line.split() if cell.strip()]
                if row:
                    rows.append(row)
            
            if headers and rows:
                return {
                    'headers': headers,
                    'rows': rows
                }
            
        except Exception as e:
            print(f"Table extraction error: {e}")
        
        return None
