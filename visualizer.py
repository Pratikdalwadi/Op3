from PIL import Image, ImageDraw, ImageFont
from typing import List, Dict, Optional
from utils import normalize_coord

class Visualizer:
    """Handles visualization of bounding boxes and annotations"""
    
    def __init__(self):
        try:
            self.font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 20)
        except:
            self.font = ImageFont.load_default()
        
        self.colors = {
            'table': '#FF6B6B',
            'text': '#4ECDC4',
            'default': '#95E1D3',
            'highlight': '#FFD700'
        }
    
    def draw_bounding_boxes(self, image: Image.Image, regions: List[Dict], highlighted_region: int = None) -> Image.Image:
        """Draw bounding boxes on image with optional highlighting"""
        img_copy = image.copy()
        draw = ImageDraw.Draw(img_copy, 'RGBA')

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
                color = self.colors['highlight']
                width = 5
            else:
                color = self.colors['table'] if is_table else self.colors['text']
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
            label_bbox = draw.textbbox((0, 0), label, font=self.font)
            label_width = label_bbox[2] - label_bbox[0]
            label_height = label_bbox[3] - label_bbox[1]

            label_x = max(0, min(xmin, w - label_width - 10))
            label_y = max(0, ymin - label_height - 5)

            draw.rectangle(
                [(label_x, label_y), (label_x + label_width + 6, label_y + label_height + 4)],
                fill=color,
                outline=color
            )

            # Draw label text
            draw.text(
                (label_x + 3, label_y + 2),
                label,
                fill='white',
                font=self.font
            )

        return img_copy
