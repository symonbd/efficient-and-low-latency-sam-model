import cv2
import torch
import numpy as np
import matplotlib.pyplot as plt
import os
from pathlib import Path
from segment_anything import sam_model_registry, SamAutomaticMaskGenerator
import cProfile
import pstats
from memory_profiler import profile
import time
import tracemalloc
from collections import defaultdict
import pandas as pd
import seaborn as sns
from matplotlib.gridspec import GridSpec
import textwrap

# ------------------------------
# Settings
# ------------------------------
sam_checkpoint = "sam_vit_h_4b8939.pth"
model_type = "vit_h"
try:
    script_dir = Path(__file__).parent.absolute()
except NameError:
    script_dir = Path.cwd()

device = "cpu"
torch.set_default_dtype(torch.float32)
print(f"\nUsing device: {device}")


# ------------------------------
# Enhanced Layer-wise Profiler Class for Full SAM Model
# ------------------------------
class SAMLayerProfiler:
    def __init__(self, model):
        self.model = model
        self.times = defaultdict(float)
        self.memories = defaultdict(float)
        self.call_counts = defaultdict(int)
        self.handles = []
        self.module_types = {}

    def _start_tracemalloc(self):
        tracemalloc.start()

    def _stop_tracemalloc(self):
        current, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        return peak / (1024 ** 2)  # Convert bytes to MB

    def _hook(self, name, module):
        def hook(module, input, output):
            start_time = time.time()
            self._start_tracemalloc()
            # Forward already done by PyTorch, so just measure memory after
            peak_mem = self._stop_tracemalloc()
            elapsed = time.time() - start_time
            self.times[name] += elapsed
            self.memories[name] = max(self.memories[name], peak_mem)
            self.call_counts[name] += 1

            # Store module type for categorization
            module_type = type(module).__name__
            if name not in self.module_types:
                self.module_types[name] = module_type

        return hook

    def register_hooks(self):
        for name, module in self.model.named_modules():
            if name == "":
                continue
            handle = module.register_forward_hook(self._hook(name, module))
            self.handles.append(handle)

    def remove_hooks(self):
        for handle in self.handles:
            handle.remove()

    def print_summary(self):
        print("\nSAM Layer-wise profiling summary (time in seconds, peak memory in MB):")
        print(f"{'Layer':60} | {'Type':20} | {'Time':>10} | {'Peak Mem':>10} | {'Calls':>6}")
        print("-" * 120)
        for layer, t in sorted(self.times.items(), key=lambda x: x[1], reverse=True):
            mem = self.memories[layer]
            calls = self.call_counts[layer]
            module_type = self.module_types.get(layer, "Unknown")
            print(f"{layer:60} | {module_type:20} | {t:10.6f} | {mem:10.3f} | {calls:6}")

    def get_summary_dataframe(self):
        data = []
        for layer in self.times.keys():
            module_type = self.module_types.get(layer, "Unknown")
            data.append({
                'Layer': layer,
                'ShortLayer': self._shorten_layer_name(layer),
                'Type': module_type,
                'Time (s)': self.times[layer],
                'Peak Memory (MB)': self.memories[layer],
                'Calls': self.call_counts[layer],
                'Time per Call (ms)': (self.times[layer] / self.call_counts[layer]) * 1000 if self.call_counts[
                                                                                                  layer] > 0 else 0
            })
        return pd.DataFrame(data)

    def _shorten_layer_name(self, layer_name):
        """Shorten long layer names for better visualization"""
        # Remove common prefixes
        short_name = layer_name
        prefixes = ['image_encoder.', 'mask_decoder.', 'prompt_encoder.', 'model.']
        for prefix in prefixes:
            if short_name.startswith(prefix):
                short_name = short_name[len(prefix):]

        # Shorten specific patterns
        short_name = short_name.replace('blocks.', 'blk')
        short_name = short_name.replace('attn.', 'attn')
        short_name = short_name.replace('mlp.', 'mlp')
        short_name = short_name.replace('norm.', 'norm')
        short_name = short_name.replace('proj', 'p')

        # Limit length
        if len(short_name) > 30:
            short_name = short_name[:27] + '...'

        return short_name

    def get_component_summary(self):
        """Group by model components (image_encoder, mask_decoder, prompt_encoder)"""
        component_times = defaultdict(float)
        component_memory = defaultdict(float)
        component_calls = defaultdict(int)

        for layer, time_val in self.times.items():
            if 'image_encoder' in layer:
                component = 'image_encoder'
            elif 'mask_decoder' in layer:
                component = 'mask_decoder'
            elif 'prompt_encoder' in layer:
                component = 'prompt_encoder'
            else:
                component = 'other'

            component_times[component] += time_val
            component_memory[component] = max(component_memory[component], self.memories[layer])
            component_calls[component] += self.call_counts[layer]

        return component_times, component_memory, component_calls


# ------------------------------
# Automatic image file detection
# ------------------------------
def find_image_file(directory):
    for ext in ['.jpg', '.jpeg', '.png']:
        for file in directory.glob(f'*{ext}'):
            return file
    return None


image_file = find_image_file(script_dir)
if image_file is None:
    raise FileNotFoundError(f"No image file found in {script_dir}")

print(f"Found image: {image_file.name}")

# Check model checkpoint file
if not os.path.exists(sam_checkpoint):
    available_files = [f for f in os.listdir(script_dir) if f.endswith('.pth')]
    raise FileNotFoundError(f"SAM checkpoint not found. Available: {available_files}")


# ------------------------------
# Profiled Functions
# ------------------------------
@profile
def load_sam_model():
    print("Loading SAM model...")
    sam = sam_model_registry[model_type](checkpoint=sam_checkpoint)
    sam.to(device=device)
    for name, param in sam.named_parameters():
        param.data = param.data.float()
    print("Model loaded successfully")
    return sam


@profile
def create_mask_generator(sam):
    return SamAutomaticMaskGenerator(
        model=sam,
        points_per_side=32,
        pred_iou_thresh=0.86,
        stability_score_thresh=0.92,
        crop_n_layers=1,
        crop_n_points_downscale_factor=2,
        min_mask_region_area=100,
    )


@profile
def load_and_prepare_image(image_path):
    print(f"\nLoading image: {image_path.name}")
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError("Failed to read image")

    max_dim = 1024
    h, w = image.shape[:2]
    if max(h, w) > max_dim:
        scale = max_dim / max(h, w)
        new_h, new_w = int(h * scale), int(w * scale)
        image = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
        print(f"Resized to {new_w}x{new_h}")
    else:
        print(f"Dimensions: {w}x{h}")

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = image.astype(np.float32) / 255.0
    return image


@profile
def generate_masks(mask_gen, image):
    print("\nGenerating masks...")
    masks = mask_gen.generate(image)
    print(f"Generated {len(masks)} masks")
    return masks


# ------------------------------
# Enhanced Visualization Functions
# ------------------------------
def show_anns(anns, image):
    if len(anns) == 0:
        return
    sorted_anns = sorted(anns, key=lambda x: x['area'], reverse=True)
    ax = plt.gca()
    ax.set_autoscale_on(False)
    img = np.ones((sorted_anns[0]['segmentation'].shape[0],
                   sorted_anns[0]['segmentation'].shape[1], 4))
    img[:, :, 3] = 0
    for ann in sorted_anns:
        m = ann['segmentation']
        color_mask = np.concatenate([np.random.random(3), [0.35]])
        img[m] = color_mask
    ax.imshow(img)


def visualize_image_encoder_metrics(layer_profiler, image_name):
    """Create visualizations specifically for image encoder"""
    df = layer_profiler.get_summary_dataframe()

    # Filter for image encoder layers only
    image_encoder_df = df[df['Layer'].str.contains('image_encoder')]

    if len(image_encoder_df) == 0:
        print("No image encoder layers found in profiling data")
        return None

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 10))
    fig.suptitle(f'SAM Image Encoder Analysis - {image_name}', fontsize=16, fontweight='bold')

    # Plot 1: Top 5 image encoder layers by time consumption
    top_time = image_encoder_df.nlargest(5, 'Time (s)')
    bars = ax1.barh(range(len(top_time)), top_time['Time (s)'])
    ax1.set_yticks(range(len(top_time)))
    ax1.set_yticklabels(top_time['ShortLayer'], fontsize=10)
    ax1.set_xlabel('Time (seconds)', fontweight='bold')
    ax1.set_title('Top 5 Layers by Time Consumption', fontweight='bold', fontsize=12)
    ax1.grid(axis='x', alpha=0.3)
    for i, bar in enumerate(bars):
        width = bar.get_width()
        ax1.text(width + 0.001, bar.get_y() + bar.get_height() / 2,
                 f'{width:.4f}s', ha='left', va='center', fontsize=9, fontweight='bold')

    # Plot 2: Top 5 image encoder layers by memory usage
    top_memory = image_encoder_df.nlargest(5, 'Peak Memory (MB)')
    bars = ax2.barh(range(len(top_memory)), top_memory['Peak Memory (MB)'])
    ax2.set_yticks(range(len(top_memory)))
    ax2.set_yticklabels(top_memory['ShortLayer'], fontsize=10)
    ax2.set_xlabel('Peak Memory (MB)', fontweight='bold')
    ax2.set_title('Top 5 Layers by Memory Usage', fontweight='bold', fontsize=12)
    ax2.grid(axis='x', alpha=0.3)
    for i, bar in enumerate(bars):
        width = bar.get_width()
        ax2.text(width + 0.1, bar.get_y() + bar.get_height() / 2,
                 f'{width:.2f}MB', ha='left', va='center', fontsize=9, fontweight='bold')

    plt.tight_layout()
    return fig


def visualize_mask_decoder_metrics(layer_profiler, image_name):
    """Create visualizations specifically for mask decoder"""
    df = layer_profiler.get_summary_dataframe()

    # Filter for mask decoder layers only
    mask_decoder_df = df[df['Layer'].str.contains('mask_decoder')]

    if len(mask_decoder_df) == 0:
        print("No mask decoder layers found in profiling data")
        return None

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 10))
    fig.suptitle(f'SAM Mask Decoder Analysis - {image_name}', fontsize=16, fontweight='bold')

    # Plot 1: Top 5 mask decoder layers by time consumption
    top_time = mask_decoder_df.nlargest(5, 'Time (s)')
    bars = ax1.barh(range(len(top_time)), top_time['Time (s)'])
    ax1.set_yticks(range(len(top_time)))
    ax1.set_yticklabels(top_time['ShortLayer'], fontsize=10)
    ax1.set_xlabel('Time (seconds)', fontweight='bold')
    ax1.set_title('Top 5 Layers by Time Consumption', fontweight='bold', fontsize=12)
    ax1.grid(axis='x', alpha=0.3)
    for i, bar in enumerate(bars):
        width = bar.get_width()
        ax1.text(width + 0.001, bar.get_y() + bar.get_height() / 2,
                 f'{width:.4f}s', ha='left', va='center', fontsize=9, fontweight='bold')

    # Plot 2: Top 5 mask decoder layers by memory usage
    top_memory = mask_decoder_df.nlargest(5, 'Peak Memory (MB)')
    bars = ax2.barh(range(len(top_memory)), top_memory['Peak Memory (MB)'])
    ax2.set_yticks(range(len(top_memory)))
    ax2.set_yticklabels(top_memory['ShortLayer'], fontsize=10)
    ax2.set_xlabel('Peak Memory (MB)', fontweight='bold')
    ax2.set_title('Top 5 Layers by Memory Usage', fontweight='bold', fontsize=12)
    ax2.grid(axis='x', alpha=0.3)
    for i, bar in enumerate(bars):
        width = bar.get_width()
        ax2.text(width + 0.1, bar.get_y() + bar.get_height() / 2,
                 f'{width:.2f}MB', ha='left', va='center', fontsize=9, fontweight='bold')

    plt.tight_layout()
    return fig


def visualize_prompt_encoder_metrics(layer_profiler, image_name):
    """Create visualizations specifically for prompt encoder"""
    df = layer_profiler.get_summary_dataframe()

    # Filter for prompt encoder layers only
    prompt_encoder_df = df[df['Layer'].str.contains('prompt_encoder')]

    if len(prompt_encoder_df) == 0:
        print("No prompt encoder layers found in profiling data")
        return None

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 10))
    fig.suptitle(f'SAM Prompt Encoder Analysis - {image_name}', fontsize=16, fontweight='bold')

    # Plot 1: Top 5 prompt encoder layers by time consumption
    top_time = prompt_encoder_df.nlargest(5, 'Time (s)')
    bars = ax1.barh(range(len(top_time)), top_time['Time (s)'])
    ax1.set_yticks(range(len(top_time)))
    ax1.set_yticklabels(top_time['ShortLayer'], fontsize=10)
    ax1.set_xlabel('Time (seconds)', fontweight='bold')
    ax1.set_title('Top 5 Layers by Time Consumption', fontweight='bold', fontsize=12)
    ax1.grid(axis='x', alpha=0.3)
    for i, bar in enumerate(bars):
        width = bar.get_width()
        ax1.text(width + 0.001, bar.get_y() + bar.get_height() / 2,
                 f'{width:.4f}s', ha='left', va='center', fontsize=9, fontweight='bold')

    # Plot 2: Top 5 prompt encoder layers by memory usage
    top_memory = prompt_encoder_df.nlargest(5, 'Peak Memory (MB)')
    bars = ax2.barh(range(len(top_memory)), top_memory['Peak Memory (MB)'])
    ax2.set_yticks(range(len(top_memory)))
    ax2.set_yticklabels(top_memory['ShortLayer'], fontsize=10)
    ax2.set_xlabel('Peak Memory (MB)', fontweight='bold')
    ax2.set_title('Top 5 Layers by Memory Usage', fontweight='bold', fontsize=12)
    ax2.grid(axis='x', alpha=0.3)
    for i, bar in enumerate(bars):
        width = bar.get_width()
        ax2.text(width + 0.1, bar.get_y() + bar.get_height() / 2,
                 f'{width:.2f}MB', ha='left', va='center', fontsize=9, fontweight='bold')

    plt.tight_layout()
    return fig


def visualize_performance_metrics(layer_profiler, total_time, total_masks, image_name):
    """Create optimized visualizations for performance metrics"""
    df = layer_profiler.get_summary_dataframe()
    component_times, component_memory, component_calls = layer_profiler.get_component_summary()

    # Create a single comprehensive figure with subplots
    fig = plt.figure(figsize=(22, 18))
    fig.suptitle(f'SAM Performance Analysis - {image_name}', fontsize=20, fontweight='bold')

    # Create grid layout with more space
    gs = GridSpec(3, 2, figure=fig, hspace=0.4, wspace=0.4)

    # Plot 1: Top 5 layers by time consumption
    ax1 = fig.add_subplot(gs[0, 0])
    top_time = df.nlargest(5, 'Time (s)')
    bars = ax1.barh(range(len(top_time)), top_time['Time (s)'], color='skyblue')
    ax1.set_yticks(range(len(top_time)))
    ax1.set_yticklabels(top_time['ShortLayer'], fontsize=11)
    ax1.set_xlabel('Time (seconds)', fontweight='bold', fontsize=12)
    ax1.set_title('Top 5 Time-Consuming Layers', fontweight='bold', fontsize=14)
    ax1.grid(axis='x', alpha=0.3)
    for i, bar in enumerate(bars):
        width = bar.get_width()
        ax1.text(width + 0.001, bar.get_y() + bar.get_height() / 2,
                 f'{width:.4f}s', ha='left', va='center', fontsize=10, fontweight='bold')

    # Plot 2: Component-wise time distribution
    ax2 = fig.add_subplot(gs[0, 1])
    wedges, texts, autotexts = ax2.pie(component_times.values(), labels=component_times.keys(),
                                       autopct='%1.1f%%', startangle=90, textprops={'fontsize': 11})
    for autotext in autotexts:
        autotext.set_color('white')
        autotext.set_fontweight('bold')
        autotext.set_fontsize(11)
    ax2.set_title('Time Distribution by SAM Components', fontweight='bold', fontsize=14)

    # Plot 3: Top 5 layers by memory usage
    ax3 = fig.add_subplot(gs[1, 0])
    memory_data = []
    for layer, mem in layer_profiler.memories.items():
        if mem > 0:  # Only include layers with memory usage
            memory_data.append({'Layer': layer, 'Memory (MB)': mem})

    memory_df = pd.DataFrame(memory_data)
    memory_df['ShortLayer'] = memory_df['Layer'].apply(layer_profiler._shorten_layer_name)
    memory_df = memory_df.nlargest(5, 'Memory (MB)')

    bars = ax3.barh(range(len(memory_df)), memory_df['Memory (MB)'], color='lightgreen')
    ax3.set_yticks(range(len(memory_df)))
    ax3.set_yticklabels(memory_df['ShortLayer'], fontsize=11)
    ax3.set_xlabel('Peak Memory (MB)', fontweight='bold', fontsize=12)
    ax3.set_title('Top 5 Memory-Consuming Layers', fontweight='bold', fontsize=14)
    ax3.grid(axis='x', alpha=0.3)
    for i, bar in enumerate(bars):
        width = bar.get_width()
        ax3.text(width + 0.1, bar.get_y() + bar.get_height() / 2,
                 f'{width:.2f}MB', ha='left', va='center', fontsize=10, fontweight='bold')

    # Plot 4: Component details
    ax4 = fig.add_subplot(gs[1, 1])
    component_data = []
    for component, time_val in component_times.items():
        component_data.append({
            'Component': component,
            'Time (s)': time_val,
            'Peak Memory (MB)': component_memory[component],
        })
    component_df = pd.DataFrame(component_data)

    x = range(len(component_df))
    width = 0.35
    bars1 = ax4.bar([i - width / 2 for i in x], component_df['Time (s)'], width, label='Time (s)', color='skyblue')
    bars2 = ax4.bar([i + width / 2 for i in x], component_df['Peak Memory (MB)'], width,
                    label='Peak Memory (MB)', color='lightgreen')

    ax4.set_xlabel('Component', fontweight='bold', fontsize=12)
    ax4.set_ylabel('Value', fontweight='bold', fontsize=12)
    ax4.set_title('Component-wise Performance', fontweight='bold', fontsize=14)
    ax4.set_xticks(x)
    ax4.set_xticklabels(component_df['Component'], fontsize=11)
    ax4.legend(fontsize=11)
    ax4.grid(axis='y', alpha=0.3)

    # Add value labels
    for i, (bar1, bar2) in enumerate(zip(bars1, bars2)):
        ax4.text(bar1.get_x() + bar1.get_width() / 2, bar1.get_height() + max(component_df['Time (s)']) * 0.01,
                 f'{bar1.get_height():.2f}s', ha='center', va='bottom', fontsize=10, fontweight='bold')
        ax4.text(bar2.get_x() + bar2.get_width() / 2, bar2.get_height() + max(component_df['Peak Memory (MB)']) * 0.01,
                 f'{bar2.get_height():.2f}MB', ha='center', va='bottom', fontsize=10, fontweight='bold')

    # Plot 5: Overall performance summary
    ax5 = fig.add_subplot(gs[2, :])
    ax5.axis('tight')
    ax5.axis('off')

    summary_data = {
        'Total Inference Time (s)': total_time,
        'Number of Masks': total_masks,
        'Time per Mask (ms)': (total_time / total_masks * 1000) if total_masks > 0 else 0,
        'Model Parameters (M)': sum(p.numel() for p in sam.parameters()) / 1e6,
        'Image Encoder Time (%)': (component_times['image_encoder'] / total_time * 100) if total_time > 0 else 0,
        'Mask Decoder Time (%)': (component_times['mask_decoder'] / total_time * 100) if total_time > 0 else 0,
        'Prompt Encoder Time (%)': (component_times['prompt_encoder'] / total_time * 100) if total_time > 0 else 0
    }

    summary_df = pd.DataFrame(list(summary_data.items()), columns=['Metric', 'Value'])
    table = ax5.table(cellText=summary_df.values, colLabels=summary_df.columns,
                      cellLoc='center', loc='center', bbox=[0.1, 0.1, 0.8, 0.8])
    table.auto_set_font_size(False)
    table.set_fontsize(12)
    table.scale(1.2, 2)
    for (i, j), cell in table.get_celld().items():
        if i == 0:  # Header row
            cell.set_text_props(fontweight='bold', color='white')
            cell.set_facecolor('#4F81BD')
    ax5.set_title('Overall SAM Performance Summary', fontweight='bold', fontsize=16, pad=20)

    plt.tight_layout()
    return fig


def visualize_segmentation_results(image, masks):
    """Create optimized visualization of segmentation results"""
    fig, axes = plt.subplots(2, 2, figsize=(16, 14))
    fig.suptitle('SAM Segmentation Results', fontsize=20, fontweight='bold')

    # Original image
    axes[0, 0].imshow(image)
    axes[0, 0].set_title('Original Image', fontweight='bold', fontsize=14)
    axes[0, 0].axis('off')

    # All masks overlay
    axes[0, 1].imshow(image)
    show_anns(masks, image)
    axes[0, 1].set_title(f'All Masks ({len(masks)} total)', fontweight='bold', fontsize=14)
    axes[0, 1].axis('off')

    # Top 5 largest masks
    axes[1, 0].imshow(image)
    if len(masks) > 0:
        top_masks = sorted(masks, key=lambda x: x['area'], reverse=True)[:5]
        show_anns(top_masks, image)
    axes[1, 0].set_title('Top 5 Largest Masks', fontweight='bold', fontsize=14)
    axes[1, 0].axis('off')

    # Mask quality metrics
    if len(masks) > 0:
        areas = [m['area'] for m in masks]
        pred_iou = [m['predicted_iou'] for m in masks]
        stability = [m['stability_score'] for m in masks]

        axes[1, 1].barh(['Min', 'Max', 'Avg'],
                        [min(areas), max(areas), sum(areas) / len(areas)],
                        color=['lightcoral', 'lightgreen', 'lightblue'])
        axes[1, 1].set_title('Mask Areas (pixels)', fontweight='bold', fontsize=14)
        axes[1, 1].set_xlabel('Area (pixels)', fontweight='bold')

        # Add a twin axis for quality scores
        ax2 = axes[1, 1].twinx()
        ax2.plot([sum(pred_iou) / len(pred_iou), sum(stability) / len(stability)],
                 [0, 1], 'ro-', markersize=10, linewidth=2, label='Avg Scores')
        ax2.set_ylim(0, 1)
        ax2.set_ylabel('Quality Scores', fontweight='bold')
        ax2.legend(loc='lower right')

    plt.tight_layout()
    return fig


def export_report(layer_profiler, total_time, total_masks, image_name, output_dir="sam_profiler_reports"):
    """Export a comprehensive profiling report"""
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)

    # Create performance metrics visualization
    perf_fig = visualize_performance_metrics(layer_profiler, total_time, total_masks, image_name)
    perf_fig.savefig(f"{output_dir}/{image_name}_performance_metrics.png", dpi=150, bbox_inches='tight')
    plt.close(perf_fig)

    # Create component-specific visualizations
    image_encoder_fig = visualize_image_encoder_metrics(layer_profiler, image_name)
    if image_encoder_fig:
        image_encoder_fig.savefig(f"{output_dir}/{image_name}_image_encoder_metrics.png", dpi=150, bbox_inches='tight')
        plt.close(image_encoder_fig)

    mask_decoder_fig = visualize_mask_decoder_metrics(layer_profiler, image_name)
    if mask_decoder_fig:
        mask_decoder_fig.savefig(f"{output_dir}/{image_name}_mask_decoder_metrics.png", dpi=150, bbox_inches='tight')
        plt.close(mask_decoder_fig)

    prompt_encoder_fig = visualize_prompt_encoder_metrics(layer_profiler, image_name)
    if prompt_encoder_fig:
        prompt_encoder_fig.savefig(f"{output_dir}/{image_name}_prompt_encoder_metrics.png", dpi=150,
                                   bbox_inches='tight')
        plt.close(prompt_encoder_fig)

    # Create dataframe with all layer details
    df = layer_profiler.get_summary_dataframe()
    df.to_csv(f"{output_dir}/{image_name}_layer_details.csv", index=False)

    # Get component summary
    component_times, component_memory, component_calls = layer_profiler.get_component_summary()

    # Create summary report
    with open(f"{output_dir}/{image_name}_summary.txt", "w") as f:
        f.write("SAM Profiler Summary Report\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"Image: {image_name}\n")
        f.write(f"Model: {model_type}\n")
        f.write(f"Device: {device}\n")
        f.write(f"Total inference time: {total_time:.4f} seconds\n")
        f.write(f"Number of masks generated: {total_masks}\n")
        f.write(f"Time per mask: {(total_time / total_masks * 1000 if total_masks > 0 else 0):.2f} ms\n\n")

        f.write("Component-wise breakdown:\n")
        for component, time_val in component_times.items():
            f.write(f"  {component}: {time_val:.4f}s ({time_val / total_time * 100:.1f}%)\n")

        f.write("\nTop 5 most time-consuming layers:\n")
        top_layers = sorted(layer_profiler.times.items(), key=lambda x: x[1], reverse=True)[:5]
        for layer, time_val in top_layers:
            f.write(f"  {layer}: {time_val:.4f}s\n")

    print(f"Report exported to {output_dir}/ directory")


# ------------------------------
# Main Execution
# ------------------------------
def main():
    global sam  # Make sam global for access in visualization functions

    # Start overall timer
    start_time = time.time()

    sam = load_sam_model()
    mask_generator = create_mask_generator(sam)
    image = load_and_prepare_image(image_file)

    # Setup layer-wise profiler for the entire SAM model
    layer_profiler = SAMLayerProfiler(sam)
    layer_profiler.register_hooks()

    # Run inference (profiling active)
    masks = generate_masks(mask_generator, image)

    # Remove hooks after profiling
    layer_profiler.remove_hooks()

    # Calculate total inference time
    inference_time = time.time() - start_time

    # Print layer-wise profiling summary
    layer_profiler.print_summary()

    # Create visualizations
    print("\nGenerating visualizations...")

    # Performance metrics visualization
    perf_fig = visualize_performance_metrics(layer_profiler, inference_time, len(masks), image_file.stem)
    plt.show()

    # Component-specific visualizations
    image_encoder_fig = visualize_image_encoder_metrics(layer_profiler, image_file.stem)
    if image_encoder_fig:
        plt.show()

    mask_decoder_fig = visualize_mask_decoder_metrics(layer_profiler, image_file.stem)
    if mask_decoder_fig:
        plt.show()

    prompt_encoder_fig = visualize_prompt_encoder_metrics(layer_profiler, image_file.stem)
    if prompt_encoder_fig:
        plt.show()

    # Segmentation results visualization
    seg_fig = visualize_segmentation_results(image, masks)
    plt.show()

    # Export comprehensive report
    export_report(layer_profiler, inference_time, len(masks), image_file.stem)

    print("\nDisplaying segmentation results...")
    plt.figure(figsize=(15, 15))
    plt.imshow((image * 255).astype(np.uint8))
    show_anns(masks, image)
    plt.axis('off')
    plt.title('Final Segmentation Result', fontsize=16, fontweight='bold')
    plt.show()


if __name__ == "__main__":
    profiler = cProfile.Profile()
    profiler.enable()
    main()
    profiler.disable()

    # Output time profile stats
    stats = pstats.Stats(profiler).sort_stats('cumtime')
    stats.print_stats(20)