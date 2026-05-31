#!/usr/bin/env python3
"""
Patch: SAM inference with device auto-detect, safe FP16 toggle, warmup/timing,
tiling fallback for memory errors, and output saving.
"""

import argparse
import os
from pathlib import Path
import time
import json
import numpy as np
import cv2
import torch
import matplotlib.pyplot as plt
from segment_anything import sam_model_registry, SamAutomaticMaskGenerator

# ------------------------------
# Helpers
# ------------------------------
def detect_device(prefer="auto"):
    if prefer == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def find_image_file(directory):
    for ext in ['.jpg', '.jpeg', '.png']:
        for file in directory.glob(f'*{ext}'):
            return file
    return None


def overlay_and_save(image_np, masks, out_path):
    # image_np: HxWx3 RGB in [0,1] float32
    overlay = (image_np * 255).astype(np.uint8).copy()
    h, w = overlay.shape[:2]
    canvas = overlay.copy()
    for ann in sorted(masks, key=lambda x: x["area"], reverse=True):
        m = ann["segmentation"].astype(bool)
        color = (np.random.randint(50,255), np.random.randint(50,255), np.random.randint(50,255))
        canvas[m] = (0.6 * canvas[m].astype(float) + 0.4 * np.array(color)).astype(np.uint8)
    cv2.imwrite(str(out_path), cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))


def tile_image(image, tile_size=512, overlap=64):
    h, w = image.shape[:2]
    tiles = []
    ys = list(range(0, h, tile_size - overlap))
    xs = list(range(0, w, tile_size - overlap))
    for y in ys:
        for x in xs:
            y0 = y
            x0 = x
            y1 = min(h, y + tile_size)
            x1 = min(w, x + tile_size)
            tile = image[y0:y1, x0:x1]
            tiles.append(((y0, x0, y1, x1), tile))
    return tiles


def merge_tile_masks(tiles_info):
    # Very simple merging: translate mask coordinates to image and keep them.
    merged = []
    for (y0, x0, y1, x1), masks in tiles_info:
        h_t, w_t = y1 - y0, x1 - x0
        for m in masks:
            seg = m["segmentation"]
            # seg shape equals tile shape: place into global coords
            full_seg = np.zeros((global_h, global_w), dtype=np.bool_)
            full_seg[y0:y1, x0:x1] = seg.astype(bool)
            new_ann = m.copy()
            new_ann["segmentation"] = full_seg
            new_ann["area"] = int(full_seg.sum())
            merged.append(new_ann)
    return merged


# ------------------------------
# Main
# ------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", "-c", type=str, default="sam_vit_h_4b8939.pth")
    parser.add_argument("--model-type", default="vit_h")
    parser.add_argument("--image", "-i", type=str, default=None, help="path to image (or directory)")
    parser.add_argument("--fp16", action="store_true", help="use half precision for model weights (safe toggle)")
    parser.add_argument("--max-dim", type=int, default=1024, help="max image dimension (rescale if larger)")
    parser.add_argument("--save-dir", type=str, default="outputs")
    parser.add_argument("--warmup", type=int, default=3)
    args = parser.parse_args()

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    # Detect device
    device = detect_device()
    print(f"Using device: {device}")

    # Resolve image path
    if args.image is None:
        script_dir = Path.cwd()
        image_file = find_image_file(script_dir)
        if image_file is None:
            raise FileNotFoundError("No image found in current directory. Provide --image.")
    else:
        image_path = Path(args.image)
        if image_path.is_dir():
            image_file = find_image_file(image_path)
            if image_file is None:
                raise FileNotFoundError(f"No image found in {image_path}")
        else:
            image_file = image_path
    print(f"Image: {image_file}")

    # Check checkpoint
    if not os.path.exists(args.checkpoint):
        raise FileNotFoundError(f"SAM checkpoint not found: {args.checkpoint}")

    # Load model
    print("Loading SAM model...")
    sam = sam_model_registry[args.model_type](checkpoint=args.checkpoint)
    sam.to(device=device)
    sam.eval()

    # Apply fp16 to model weights if requested (best-effort)
    if args.fp16:
        try:
            # Convert parameters to half. keep buffers that fail in float.
            for name, p in sam.named_parameters():
                p.data = p.data.half()
            for name, b in sam.named_buffers():
                try:
                    b.data = b.data.half()
                except Exception:
                    pass
            print("Converted model parameters to FP16 (half). Validate results visually.")
        except Exception as e:
            print("FP16 conversion failed:", e)
            print("Proceeding with FP32 model.")

    # Setup mask generator with conservative defaults
    mask_generator = SamAutomaticMaskGenerator(
        model=sam,
        points_per_side=32,
        pred_iou_thresh=0.86,
        stability_score_thresh=0.92,
        crop_n_layers=1,
        crop_n_points_downscale_factor=2,
        min_mask_region_area=100,
    )

    # Load image and preprocess
    img = cv2.imread(str(image_file))
    if img is None:
        raise RuntimeError("cv2 failed to read image")
    h0, w0 = img.shape[:2]
    max_dim = args.max_dim
    if max(h0, w0) > max_dim:
        scale = max_dim / max(h0, w0)
        new_h, new_w = int(h0 * scale), int(w0 * scale)
        img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
        print(f"Resized {w0}x{h0} -> {new_w}x{new_h}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    image = img.astype(np.float32) / 255.0  # SAM expects float image in [0,1]

    # Warmup & timing
    print("Warming up model...")
    try:
        for _ in range(args.warmup):
            _ = mask_generator.generate(image)
    except Exception as e:
        print("Warmup generated exception (falling back to tiling if memory issue):", e)

    # Timed runs
    try:
        print("Running mask generation (timed)...")
        n_runs = 2
        t0 = time.perf_counter()
        results = None
        for _ in range(n_runs):
            results = mask_generator.generate(image)
        t = (time.perf_counter() - t0) / n_runs
        print(f"Avg inference time: {t*1000:.1f} ms")
        masks = results
    except Exception as e:
        # If memory/MPS-related errors occur, fallback to tiling
        print("Mask generation failed:", e)
        print("Attempting tiled inference fallback (smaller crops)...")
        tiles = tile_image(image, tile_size=512, overlap=64)
        tiles_info = []
        for (y0, x0, y1, x1), tile in tiles:
            try:
                tile_masks = mask_generator.generate(tile)
                tiles_info.append(((y0, x0, y1, x1), tile_masks))
            except Exception as e_tile:
                print(f"Tiled generate failed for tile {(y0,x0,y1,x1)}: {e_tile}")
                # skip tile or try smaller tile in future iterations
        # Merge tile masks into full-image masks
        global global_h, global_w
        global_h, global_w = image.shape[:2]
        masks = merge_tile_masks(tiles_info)

    # Save outputs
    timestamp = int(time.time())
    masks_path = save_dir / f"masks_{timestamp}.npz"
    # Convert segmentation masks to boolean arrays and save meta
    np_masks = []
    for i, m in enumerate(masks):
        seg = m["segmentation"].astype(np.uint8)
        np_masks.append(seg)
    np.savez_compressed(str(masks_path), masks=np.stack(np_masks, axis=0))
    print(f"Saved masks to: {masks_path}")

    # Save overlay image for quick visual check
    overlay_path = save_dir / f"overlay_{timestamp}.png"
    overlay_and_save(image, masks, overlay_path)
    print(f"Saved overlay to: {overlay_path}")

    # Save metadata
    meta = {
        "image": str(image_file),
        "device": str(device),
        "model_type": args.model_type,
        "fp16": bool(args.fp16),
        "num_masks": len(masks),
    }
    (save_dir / f"meta_{timestamp}.json").write_text(json.dumps(meta, indent=2))
    print("Done.")


if __name__ == "__main__":
    main()