# ------------------------------
# Enhanced Component Analysis Functions
# ------------------------------
def get_detailed_component_summary(layer_profiler):
    """Get detailed breakdown for all three main SAM components"""
    component_details = {
        'image_encoder': defaultdict(float),
        'mask_decoder': defaultdict(float),
        'prompt_encoder': defaultdict(float),
        'other': defaultdict(float)
    }

    component_memory = {
        'image_encoder': 0,
        'mask_decoder': 0,
        'prompt_encoder': 0,
        'other': 0
    }

    component_call_counts = {
        'image_encoder': 0,
        'mask_decoder': 0,
        'prompt_encoder': 0,
        'other': 0
    }

    for layer, time_val in layer_profiler.times.items():
        if 'image_encoder' in layer:
            component = 'image_encoder'
        elif 'mask_decoder' in layer:
            component = 'mask_decoder'
        elif 'prompt_encoder' in layer:
            component = 'prompt_encoder'
        else:
            component = 'other'

        component_details[component]['total_time'] += time_val
        component_memory[component] = max(component_memory[component], layer_profiler.memories[layer])
        component_call_counts[component] += layer_profiler.call_counts[layer]

        # Track by module type within each component
        module_type = layer_profiler.module_types.get(layer, "Unknown")
        if module_type not in component_details[component]:
            component_details[component][module_type] = 0
        component_details[component][module_type] += time_val

    return component_details, component_memory, component_call_counts


def print_detailed_component_summary(component_details, component_memory, component_call_counts):
    """Print detailed breakdown for each component"""
    print("\n" + "=" * 80)
    print("DETAILED COMPONENT-WISE ANALYSIS")
    print("=" * 80)

    for component in ['image_encoder', 'mask_decoder', 'prompt_encoder', 'other']:
        if component_details[component]['total_time'] > 0:
            print(f"\n{component.upper()}:")
            print(f"  Total Time: {component_details[component]['total_time']:.4f}s")
            print(f"  Peak Memory: {component_memory[component]:.2f}MB")
            print(f"  Total Calls: {component_call_counts[component]}")

            # Print breakdown by module type
            print("  Time by module type:")
            for module_type, time_val in component_details[component].items():
                if module_type != 'total_time' and time_val > 0:
                    percentage = (time_val / component_details[component]['total_time']) * 100
                    print(f"    {module_type}: {time_val:.4f}s ({percentage:.1f}%)")


def visualize_component_details(component_details, component_memory):
    """Create detailed visualizations for each component"""
    # Filter out components with no time
    active_components = {k: v for k, v in component_details.items() if v['total_time'] > 0}

    # Create subplots for each component
    n_components = len(active_components)
    fig, axes = plt.subplots(2, n_components, figsize=(6 * n_components, 10))

    if n_components == 1:
        axes = axes.reshape(2, 1)

    for i, (component, details) in enumerate(active_components.items()):
        # Time distribution by module type (pie chart)
        module_types = [k for k in details.keys() if k != 'total_time']
        time_values = [details[mt] for mt in module_types]

        if len(module_types) > 0:
            ax1 = axes[0, i] if n_components > 1 else axes[0]
            wedges, texts, autotexts = ax1.pie(time_values, labels=module_types, autopct='%1.1f%%')
            for autotext in autotexts:
                autotext.set_color('white')
                autotext.set_fontweight('bold')
            ax1.set_title(f'{component.upper()}\nTime by Module Type')

        # Memory usage (bar chart)
        ax2 = axes[1, i] if n_components > 1 else axes[1]
        ax2.bar(['Peak Memory'], [component_memory[component]])
        ax2.set_ylabel('Memory (MB)')
        ax2.set_title(f'Peak Memory Usage')

        # Add value label on bar
        for j, v in enumerate([component_memory[component]]):
            ax2.text(j, v + 0.1, f'{v:.2f}MB', ha='center', va='bottom')

    plt.tight_layout()
    return fig


# ------------------------------
# Modified export_report function
# ------------------------------
def export_report(layer_profiler, total_time, total_masks, image_name, output_dir="sam_profiler_reports"):
    """Export a comprehensive profiling report"""
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)

    # Create performance metrics visualization
    perf_figs = visualize_performance_metrics(layer_profiler, total_time, total_masks, image_name)

    # Get detailed component analysis
    component_details, component_memory, component_call_counts = get_detailed_component_summary(layer_profiler)

    # Create component details visualization
    comp_fig = visualize_component_details(component_details, component_memory)
    comp_fig.savefig(f"{output_dir}/{image_name}_component_details.png", dpi=150, bbox_inches='tight')
    plt.close(comp_fig)

    # Save each figure separately
    fig_names = [
        "top_layers_time_consumption",
        "component_time_distribution",
        "module_type_analysis",
        "component_performance",
        "overall_summary",
        "top_layers_memory_usage",
        "component_details"
    ]

    for i, fig in enumerate(perf_figs):
        fig.savefig(f"{output_dir}/{image_name}_{fig_names[i]}.png", dpi=150, bbox_inches='tight')
        plt.close(fig)

    # Create dataframe with all layer details
    df = layer_profiler.get_summary_dataframe()
    df.to_csv(f"{output_dir}/{image_name}_layer_details.csv", index=False)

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
        for component in ['image_encoder', 'mask_decoder', 'prompt_encoder', 'other']:
            if component_details[component]['total_time'] > 0:
                percentage = (component_details[component]['total_time'] / total_time) * 100
                f.write(f"  {component}: {component_details[component]['total_time']:.4f}s ({percentage:.1f}%)\n")

                # Add module type breakdown for each component
                f.write(f"    Module type breakdown:\n")
                for module_type, time_val in component_details[component].items():
                    if module_type != 'total_time' and time_val > 0:
                        mod_percentage = (time_val / component_details[component]['total_time']) * 100
                        f.write(f"      {module_type}: {time_val:.4f}s ({mod_percentage:.1f}%)\n")

        f.write("\nTop 5 most time-consuming layers:\n")
        top_layers = sorted(layer_profiler.times.items(), key=lambda x: x[1], reverse=True)[:5]
        for layer, time_val in top_layers:
            f.write(f"  {layer}: {time_val:.4f}s\n")

    print(f"Report exported to {output_dir}/ directory")


# ------------------------------
# Modified main function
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

    # Print detailed component analysis
    component_details, component_memory, component_call_counts = get_detailed_component_summary(layer_profiler)
    print_detailed_component_summary(component_details, component_memory, component_call_counts)

    # Create visualizations
    print("\nGenerating visualizations...")

    # Performance metrics visualization - now returns multiple figures
    perf_figs = visualize_performance_metrics(layer_profiler, inference_time, len(masks), image_file.stem)

    # Component details visualization
    comp_fig = visualize_component_details(component_details, component_memory)

    # Show all figures
    for fig in perf_figs:
        plt.figure(fig.number)
        plt.show()

    plt.figure(comp_fig.number)
    plt.show()

    # Segmentation results visualization
    seg_fig = visualize_segmentation_results(image, masks)
    plt.show()

    # Export comprehensive report
    export_report(layer_profiler, inference_time, len(masks), image_file.stem)

    print("\nDisplaying segmentation results...")
    plt.figure(figsize=(20, 20))
    plt.imshow((image * 255).astype(np.uint8))
    show_anns(masks, image)
    plt.axis('off')
    plt.show()