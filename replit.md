# Smart Document Extractor - Interactive Edition

## Overview

The Smart Document Extractor is a comprehensive document processing system that extracts text and tables from documents (PDFs and images) using a combination of AI-powered analysis and computer vision techniques. The application provides an interactive Streamlit interface where users can click on extracted text to highlight corresponding regions on the source document image, creating a visual connection between the extracted data and its original location.

The system uses Google's Gemini AI for intelligent document understanding and falls back to OCR (Optical Character Recognition) when needed. It features advanced table detection using computer vision algorithms, text quality validation to filter gibberish, deduplication to prevent extracting table content twice, and provides interactive bounding box visualization for all extracted content.

## Recent Changes (October 18, 2025)

**Migration to Streamlit**: Migrated from Gradio to Streamlit for better interactivity and user experience.

**Quality Improvements**:
- Added `is_valid_text()` validation to filter out gibberish OCR extractions (phantom text with nonsense characters)
- Implemented `deduplicate_regions()` to remove text regions contained within table regions (prevents duplicate extraction)
- Enhanced click-to-highlight with auto-scroll functionality for better navigation
- Added proper region ID renumbering after deduplication to maintain consistent highlighting

## User Preferences

Preferred communication style: Simple, everyday language.

## System Architecture

### Frontend Architecture

**Technology**: Streamlit web interface

The application uses Streamlit to provide an interactive web-based UI with the following key features:
- File upload component supporting PDFs and images
- Interactive image display with clickable "Show" buttons for each region
- Real-time visual feedback with bounding box overlays
- Auto-scroll to image when regions are highlighted
- Separate display sections for tables and text regions
- Debug logs in expandable section

**Design Pattern**: Session state-driven interface with button-triggered interactions

The UI uses Streamlit's session state to manage document processing results and highlighted regions. User clicks on "Show" buttons trigger state updates and page reruns to display highlighted regions.

### Backend Architecture

**Pattern**: Modular processor pipeline with fallback strategies

The system is organized into distinct processing modules:

1. **DocumentProcessor** (`document_processor.py`) - Main orchestration class
   - Coordinates document conversion, AI analysis, and multi-tier extraction fallbacks
   - Manages rate limiting for API calls (2-second minimum interval)
   - Handles multi-page document processing
   - Integrates table detection and visualization components
   - Uses gemini-robotics-er-1.5-preview for region detection with automatic fallback to gemini-2.0-flash-exp
   - Implements three-tier text extraction: OCR → Gemini Vision → Empty state tracking
   - Enhanced table extraction using Gemini Vision API with structured JSON prompts

2. **TableDetector** (`table_detector.py`) - Computer vision table detection
   - Uses OpenCV for image analysis (Canny edge detection, Hough line transform)
   - Detects table structures based on horizontal and vertical line patterns
   - Provides fallback when AI doesn't identify tables
   - Configurable detection thresholds for sensitivity tuning

3. **Visualizer** (`visualizer.py`) - Bounding box and annotation rendering
   - Draws regions on images with different colors for tables vs text
   - Handles highlighting of selected regions
   - Manages font rendering and color schemes
   - Normalizes coordinates from 0-1000 scale to actual pixels

4. **Utilities** (`utils.py`) - Shared helper functions
   - Coordinate normalization and box cropping
   - OCR preprocessing (contrast enhancement, denoising, binarization)
   - Safe API call wrapper with retry logic and exponential backoff
   - Table formatting utilities
   - **Text quality validation** (`is_valid_text`) - Filters OCR gibberish based on alphanumeric ratio, length, and character patterns
   - **Bounding box containment check** (`box_contains_box`) - Determines if one region is contained within another for deduplication

**Processing Flow**:
1. Document upload → Convert to images (PDF conversion if needed)
2. AI analysis → Extract text/tables with bounding boxes using Gemini
3. Fallback processing → Apply OCR if AI fails or for specific regions
4. **Text validation** → Filter out gibberish OCR results, use Gemini Vision as fallback
5. Table detection → Use computer vision to validate/find tables
6. **Deduplication** → Remove text regions that are contained within table regions
7. **Region ID renumbering** → Reassign sequential IDs after deduplication
8. Visualization → Draw bounding boxes and prepare interactive display
9. Output formatting → Present extracted text with region IDs

**Error Handling**: Multi-layered approach with graceful degradation
- API failures trigger automatic retries with rate limit awareness
- OCR serves as fallback for AI extraction failures
- Image preprocessing improves OCR accuracy for poor quality documents
- Comprehensive exception handling at each processing stage

### Data Storage

**Current State**: No persistent storage (stateless processing)

The application currently operates in a stateless manner, processing documents on-demand without storing results. All data is held in memory during the request lifecycle and returned to the user through the UI.

**Data Flow**:
- Input: Raw file bytes (PDF/image) from user upload
- Processing: In-memory PIL Image objects and numpy arrays
- Output: JSON-like dictionaries containing extracted text and bounding box coordinates

### Authentication and Authorization

**Current State**: No authentication system

The application does not implement user authentication or authorization. It relies on the hosting environment (Replit) for access control.

**API Key Management**: 
- Google Gemini API key stored as environment variable (`GEMINI_API_KEY`)
- Key validation occurs at initialization in DocumentProcessor
- Application gracefully degrades to OCR-only mode if no key is provided

## External Dependencies

### Third-Party Services

**Google Gemini AI API**
- **Purpose**: Advanced document understanding and structured content extraction
- **Usage**: Primary extraction engine for text and table identification with bounding boxes
- **Configuration**: Requires `GEMINI_API_KEY` environment variable
- **Rate Limiting**: Implemented with 1-second minimum intervals between calls, exponential backoff on 429 errors
- **Fallback**: OCR processing if API is unavailable or fails

### External Libraries

**Document Processing**:
- `pdf2image`: Converts PDF files to PIL Image objects for processing
- `pytesseract`: Tesseract OCR wrapper for text extraction from images
- `google-genai`: Official Google Generative AI Python client

**Computer Vision**:
- `opencv-python` (cv2): Image processing, edge detection, line detection for table identification
- `numpy`: Array operations for image manipulation
- `PIL/Pillow`: Core image handling, drawing, and enhancement operations

**Web Interface**:
- `streamlit`: Interactive web UI framework with session state management and real-time updates

**System Requirements**:
- Tesseract OCR binary must be installed on the system
- DejaVu Sans Bold font for bounding box labels (graceful fallback to default font)
- Sufficient memory for processing large multi-page PDFs

### Integration Points

**Image Preprocessing Pipeline**:
- Contrast enhancement using PIL ImageEnhance
- Gaussian blur and bilateral filtering via OpenCV
- Adaptive thresholding for binarization
- Configurable preprocessing levels for different document qualities

**Coordinate System**:
- Google Gemini returns normalized coordinates (0-1000 scale)
- Application converts to pixel coordinates based on actual image dimensions
- Consistent normalization ensures cross-resolution compatibility