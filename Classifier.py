import cv2
import torch
import numpy as np
import matplotlib.pyplot as plt
import torchvision.transforms as T
import torch.nn.functional as F
import matplotlib.patches as patches
from pathlib import Path
import os
import json
import urllib.request
from segment_anything import sam_model_registry, SamAutomaticMaskGenerator
import torchvision.models as models
from collections import Counter

# ------------------------------
# Settings
# ------------------------------
sam_checkpoint = "sam_vit_h_4b8939.pth"
model_type = "vit_h"

try:
    script_dir = Path(__file__).parent.absolute()
except NameError:
    script_dir = Path.cwd()


# ------------------------------
# Find image file
# ------------------------------
def find_image_file(directory):
    for ext in ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']:
        for file in directory.glob(f'*{ext}'):
            return file
        for file in directory.glob(f'*{ext.upper()}'):
            return file
    return None


image_file = find_image_file(script_dir)
if image_file is None:
    raise FileNotFoundError("No image file found in script directory.")

print(f"Found image: {image_file.name}")

# ------------------------------
# Check SAM checkpoint
# ------------------------------
if not os.path.exists(sam_checkpoint):
    available_files = [f for f in os.listdir(script_dir) if f.endswith('.pth')]
    raise FileNotFoundError(
        f"SAM checkpoint not found at: {os.path.abspath(sam_checkpoint)}\n"
        f"Available .pth files: {available_files}\n"
        "Download from: https://github.com/facebookresearch/segment-anything#model-checkpoints"
    )

# ------------------------------
# Device setup
# ------------------------------
device = "cuda" if torch.cuda.is_available() else "cpu"
torch.set_default_dtype(torch.float32)
if device == "cuda":
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
print(f"Using device: {device}")

# ------------------------------
# Load SAM model
# ------------------------------
print("Loading SAM model...")
sam = sam_model_registry[model_type](checkpoint=sam_checkpoint)
sam.to(device=device)
for name, param in sam.named_parameters():
    param.data = param.data.float()
print("SAM model loaded.")

# ------------------------------
# Create mask generator with optimized parameters
# ------------------------------
mask_generator = SamAutomaticMaskGenerator(
    model=sam,
    points_per_side=24,  # Reduced from 32 for better precision
    pred_iou_thresh=0.88,  # Increased from 0.86
    stability_score_thresh=0.95,  # Increased from 0.92
    crop_n_layers=1,
    crop_n_points_downscale_factor=1,  # Changed from 2 for better precision
    min_mask_region_area=300,  # Increased from 100
    points_per_batch=64,
)

# ------------------------------
# Load and preprocess image
# ------------------------------
image = cv2.imread(str(image_file))
if image is None:
    raise ValueError("Failed to read image with OpenCV.")

# Resize only if necessary to balance performance and accuracy
max_dim = 1024
h, w = image.shape[:2]
if max(h, w) > max_dim:
    scale = max_dim / max(h, w)
    new_h, new_w = int(h * scale), int(w * scale)
    image = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
    print(f"Resized image from {w}x{h} to {new_w}x{new_h}")
else:
    print(f"Image dimensions: {w}x{h}")

image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
image_norm = image_rgb.astype(np.float32) / 255.0

# ------------------------------
# Generate masks
# ------------------------------
print("Generating masks...")
masks = mask_generator.generate(image_rgb)  # Use RGB instead of normalized
print(f"Generated {len(masks)} masks.")

# ------------------------------
# Load pretrained classifier (ResNet50 for better accuracy)
# ------------------------------
classifier = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
classifier.eval()
classifier.to(device)

# Load ImageNet class names - FIXED VERSION
class_idx_to_name = {}
try:
    url = "https://raw.githubusercontent.com/anishathalye/imagenet-simple-labels/master/imagenet-simple-labels.json"
    with urllib.request.urlopen(url) as response:
        class_names = json.loads(response.read())
        # Convert list to dictionary with index as key
        class_idx_to_name = {i: class_names[i] for i in range(len(class_names))}
    print("Successfully loaded ImageNet class names")
except Exception as e:
    print(f"Warning: Could not download class names ({e}), using numeric labels")

# ------------------------------
# Define domain mapping
# ------------------------------
domain_map = {
    # Vehicles
    'car': 'Vehicle', 'truck': 'Vehicle', 'bus': 'Vehicle', 'motorcycle': 'Vehicle',
    'bicycle': 'Vehicle', 'train': 'Vehicle', 'boat': 'Vehicle', 'airplane': 'Vehicle',
    'van': 'Vehicle', 'suv': 'Vehicle', 'limousine': 'Vehicle', 'ambulance': 'Vehicle',
    'fire engine': 'Vehicle', 'tow truck': 'Vehicle', 'trailer truck': 'Vehicle',

    # Animals
    'dog': 'Animal', 'cat': 'Animal', 'bird': 'Animal', 'horse': 'Animal',
    'cow': 'Animal', 'sheep': 'Animal', 'elephant': 'Animal', 'bear': 'Animal',
    'zebra': 'Animal', 'giraffe': 'Animal', 'lion': 'Animal', 'tiger': 'Animal',
    'leopard': 'Animal', 'fox': 'Animal', 'wolf': 'Animal', 'monkey': 'Animal',

    # People
    'person': 'Person', 'man': 'Person', 'woman': 'Person', 'child': 'Person',
    'boy': 'Person', 'girl': 'Person',

    # Furniture
    'chair': 'Furniture', 'table': 'Furniture', 'desk': 'Furniture', 'bed': 'Furniture',
    'cabinet': 'Furniture', 'bookshelf': 'Furniture', 'bench': 'Furniture',

    # Electronics
    'computer': 'Electronics', 'laptop': 'Electronics', 'monitor': 'Electronics',
    'keyboard': 'Electronics', 'mouse': 'Electronics', 'telephone': 'Electronics',
    'cell phone': 'Electronics', 'television': 'Electronics', 'camera': 'Electronics',

    # Food
    'apple': 'Food', 'banana': 'Food', 'orange': 'Food', 'strawberry': 'Food',
    'pizza': 'Food', 'hamburger': 'Food', 'sandwich': 'Food', 'donut': 'Food',
    'cake': 'Food', 'ice cream': 'Food',

    # Clothing
    'hat': 'Clothing', 'cap': 'Clothing', 'shirt': 'Clothing', 't-shirt': 'Clothing',
    'pants': 'Clothing', 'jeans': 'Clothing', 'dress': 'Clothing', 'skirt': 'Clothing',
    'shoe': 'Clothing', 'sneaker': 'Clothing', 'boot': 'Clothing',
}

# ------------------------------
# Define transforms for classifier input
# ------------------------------
transform = T.Compose([
    T.ToPILImage(),
    T.Resize((256, 256)),  # Slightly larger resize
    T.CenterCrop(224),  # Then center crop
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


# ------------------------------
# Function to extract ROI from mask
# ------------------------------
def extract_roi(image, mask):
    ys, xs = np.where(mask)
    if len(xs) == 0 or len(ys) == 0:
        return None

    # Add padding to the ROI
    padding = 15  # pixels
    x_min, x_max = max(0, xs.min() - padding), min(image.shape[1], xs.max() + padding)
    y_min, y_max = max(0, ys.min() - padding), min(image.shape[0], ys.max() + padding)

    roi = image[y_min:y_max + 1, x_min:x_max + 1]

    # Handle very small ROIs
    if roi.size == 0 or min(roi.shape[:2]) < 10:
        return None

    return roi


# ------------------------------
# Function to classify ROI
# ------------------------------
def classify_roi(roi, classifier, transform, device='cpu'):
    if roi is None:
        return None, 0.0

    # Convert back to uint8 for transformation
    roi_uint8 = (roi * 255).astype(np.uint8)

    try:
        input_tensor = transform(roi_uint8).unsqueeze(0).to(device)
        with torch.no_grad():
            outputs = classifier(input_tensor)
            probs = F.softmax(outputs, dim=1)
            conf, pred = torch.max(probs, dim=1)
        return pred.item(), conf.item()
    except Exception as e:
        print(f"Classification error: {e}")
        return None, 0.0


# ------------------------------
# Filtering thresholds
# ------------------------------
min_mask_area = 1000  # Minimum pixels in mask to consider
confidence_threshold = 0.6  # Minimum classification confidence

# ------------------------------
# Process masks: classify, categorize, and filter
# ------------------------------
results = []
print("Processing and classifying segments...")

for i, mask_info in enumerate(masks):
    mask = mask_info['segmentation']
    mask_area = np.sum(mask)

    # Skip small masks
    if mask_area < min_mask_area:
        continue

    roi = extract_roi(image_norm, mask)
    if roi is None:
        continue

    class_idx, confidence = classify_roi(roi, classifier, transform, device)

    # Skip low confidence predictions
    if confidence < confidence_threshold or class_idx is None:
        continue

    # FIXED: Handle both dictionary and list formats for class names
    if isinstance(class_idx_to_name, dict):
        class_name = class_idx_to_name.get(class_idx, f"Class_{class_idx}")
    else:
        # Fallback if it's still a list
        class_name = class_idx_to_name[class_idx] if class_idx < len(class_idx_to_name) else f"Class_{class_idx}"

    # Determine domain
    domain = "Other"
    for key in domain_map:
        if key in class_name.lower():
            domain = domain_map[key]
            break

    # Get bounding box coordinates for visualization
    ys, xs = np.where(mask)
    x_min, x_max = xs.min(), xs.max()
    y_min, y_max = ys.min(), ys.max()

    results.append({
        'mask': mask,
        'class_name': class_name,
        'confidence': confidence,
        'domain': domain,
        'bbox': (x_min, y_min, x_max, y_max)
    })

    print(f"Mask {i + 1}: {class_name} ({confidence:.2f}), Domain: {domain}")

print(f"\nFiltered down to {len(results)} relevant objects.")


# ------------------------------
# Remove duplicates (overlapping masks of same class)
# ------------------------------
def is_overlap(bbox1, bbox2, overlap_threshold=0.7):
    x1_min, y1_min, x1_max, y1_max = bbox1
    x2_min, y2_min, x2_max, y2_max = bbox2

    # Calculate intersection area
    inter_x_min = max(x1_min, x2_min)
    inter_y_min = max(y1_min, y2_min)
    inter_x_max = min(x1_max, x2_max)
    inter_y_max = min(y1_max, y2_max)

    if inter_x_max < inter_x_min or inter_y_max < inter_y_min:
        return False

    intersection = (inter_x_max - inter_x_min) * (inter_y_max - inter_y_min)
    area1 = (x1_max - x1_min) * (y1_max - y1_min)
    area2 = (x2_max - x2_min) * (y2_max - y2_min)

    # Check if overlap exceeds threshold for either box
    return intersection > overlap_threshold * min(area1, area2)


# Filter out overlapping boxes of the same class
filtered_results = []
for i, res in enumerate(results):
    keep = True
    for j, other_res in enumerate(results):
        if i != j and res['class_name'] == other_res['class_name']:
            if is_overlap(res['bbox'], other_res['bbox']):
                # Keep the one with higher confidence
                if res['confidence'] < other_res['confidence']:
                    keep = False
                    break
    if keep:
        filtered_results.append(res)

results = filtered_results
print(f"After removing duplicates: {len(results)} objects")

# ------------------------------
# Visualization with annotations
# ------------------------------
plt.figure(figsize=(20, 20))
plt.imshow(image_rgb)
ax = plt.gca()

# Color mapping for different domains
domain_colors = {
    'Vehicle': 'red',
    'Animal': 'green',
    'Person': 'blue',
    'Furniture': 'orange',
    'Electronics': 'purple',
    'Food': 'yellow',
    'Clothing': 'pink',
    'Other': 'white'
}

for res in results:
    x_min, y_min, x_max, y_max = res['bbox']
    domain = res['domain']
    color = domain_colors.get(domain, 'white')

    # Draw bounding box
    rect = patches.Rectangle((x_min, y_min), x_max - x_min, y_max - y_min,
                             linewidth=3, edgecolor=color, facecolor='none', alpha=0.8)
    ax.add_patch(rect)

    # Create label text
    label = f"{res['class_name']} ({res['confidence']:.2f})"

    # Add text background
    text_bg = patches.Rectangle((x_min, y_min - 25), len(label) * 10, 20,
                                linewidth=0, edgecolor='none', facecolor='black', alpha=0.6)
    ax.add_patch(text_bg)

    # Add text
    ax.text(x_min + 5, y_min - 10, label,
            color=color, fontsize=12, weight='bold')

plt.title(f"Detected Objects: {len(results)} items", fontsize=16)
plt.axis('off')
plt.tight_layout()

# Save the result
output_path = script_dir / f"annotated_{image_file.name}"
plt.savefig(output_path, bbox_inches='tight', pad_inches=0.1)
print(f"Annotation saved to: {output_path}")

plt.show()

# Print summary
if results:
    print("\n=== DETECTION SUMMARY ===")
    domain_counter = Counter([res['domain'] for res in results])
    for domain, count in domain_counter.items():
        print(f"{domain}: {count} objects")

    print("\nTop detected objects:")
    class_counter = Counter([res['class_name'] for res in results])
    for class_name, count in class_counter.most_common(5):
        print(f"{class_name}: {count}")
else:
    print("No objects detected. Try adjusting the parameters.")