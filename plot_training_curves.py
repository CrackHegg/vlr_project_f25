#!/usr/bin/env python3
"""
Plot training curves from TensorBoard logs.
"""

import os
import sys
import argparse
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from tensorboard.backend.event_processing import event_accumulator

def extract_scalar_events(log_dir, scalar_tag):
    """Extract scalar events from TensorBoard log directory."""
    ea = event_accumulator.EventAccumulator(log_dir)
    ea.Reload()
    
    if scalar_tag not in ea.Tags()['scalars']:
        return None
    
    events = ea.Scalars(scalar_tag)
    steps = [e.step for e in events]
    values = [e.value for e in events]
    
    return steps, values


def plot_training_curves(log_dir, output_file='training_curves.png'):
    """Plot training curves from TensorBoard logs."""
    
    print(f"Reading logs from: {log_dir}")
    
    # Collect all event accumulators from subdirectories
    all_metrics = {}
    
    # Process main log directory
    for root, dirs, files in os.walk(log_dir):
        for f in files:
            if f.startswith('events.out.tfevents'):
                event_path = os.path.join(root, f)
                dir_name = os.path.basename(root)
                
                try:
                    ea = event_accumulator.EventAccumulator(event_path)
                    ea.Reload()
                    
                    scalar_tags = ea.Tags().get('scalars', [])
                    
                    for tag in scalar_tags:
                        events = ea.Scalars(tag)
                        steps = [e.step for e in events]
                        values = [e.value for e in events]
                        
                        # Create a readable name
                        if dir_name != 'logs':
                            full_tag = f"{dir_name}/{tag}"
                        else:
                            full_tag = tag
                        
                        all_metrics[full_tag] = (steps, values)
                        print(f"  Loaded: {full_tag} ({len(steps)} points)")
                
                except Exception as e:
                    print(f"  Skipped {event_path}: {e}")
    
    if not all_metrics:
        print("No data to plot!")
        return
    
    print(f"\nTotal metrics loaded: {len(all_metrics)}")
    
    # Create figure with subplots
    num_metrics = len(all_metrics)
    fig, axes = plt.subplots(num_metrics, 1, figsize=(12, 4 * num_metrics))
    
    if num_metrics == 1:
        axes = [axes]
    
    # Plot each metric
    for idx, (tag, (steps, values)) in enumerate(all_metrics.items()):
        ax = axes[idx]
        ax.plot(steps, values, linewidth=2, label=tag)
        ax.set_xlabel('Step')
        ax.set_ylabel('Value')
        ax.set_title(tag)
        ax.grid(True, alpha=0.3)
        ax.legend()
        
        # Add statistics
        min_val = np.min(values)
        max_val = np.max(values)
        final_val = values[-1]
        ax.text(0.02, 0.98, 
                f'Min: {min_val:.4f}\nMax: {max_val:.4f}\nFinal: {final_val:.4f}',
                transform=ax.transAxes,
                verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    plt.savefig(output_file, dpi=150, bbox_inches='tight')
    print(f"\n✓ Saved plot to: {output_file}")
    plt.close()
    
    # Create a combined loss plot
    cls_loss_tag = None
    reg_loss_tag = None
    
    for tag in all_metrics.keys():
        if 'cls_loss' in tag.lower():
            cls_loss_tag = tag
        if 'reg_loss' in tag.lower():
            reg_loss_tag = tag
    
    if cls_loss_tag and reg_loss_tag:
        fig, ax = plt.subplots(1, 1, figsize=(12, 6))
        
        steps_cls, values_cls = all_metrics[cls_loss_tag]
        steps_reg, values_reg = all_metrics[reg_loss_tag]
        
        ax.plot(steps_cls, values_cls, linewidth=2, label='Classification Loss', color='blue')
        ax.plot(steps_reg, values_reg, linewidth=2, label='Regression Loss', color='red')
        
        # Plot total loss if both are available
        if len(steps_cls) == len(steps_reg):
            total_loss = [c + r for c, r in zip(values_cls, values_reg)]
            ax.plot(steps_cls, total_loss, linewidth=2, label='Total Loss', 
                   color='green', linestyle='--', alpha=0.7)
        
        ax.set_xlabel('Step', fontsize=12)
        ax.set_ylabel('Loss', fontsize=12)
        ax.set_title('Training Losses', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=11)
        
        plt.tight_layout()
        combined_file = output_file.replace('.png', '_combined.png')
        plt.savefig(combined_file, dpi=150, bbox_inches='tight')
        print(f"✓ Saved combined loss plot to: {combined_file}")
        plt.close()


def main():
    parser = argparse.ArgumentParser(description='Plot training curves from TensorBoard logs')
    parser.add_argument('--log_dir', type=str, 
                        default='/home/ubuntu/actionformer/ckpt/ego4d_goalstep_9stage_reduced/ego4d_goalstep_custom_2025-12-01 20:42:36/logs',
                        help='Path to TensorBoard log directory')
    parser.add_argument('--output', type=str, default='training_curves.png',
                        help='Output plot filename')
    
    args = parser.parse_args()
    
    if not os.path.exists(args.log_dir):
        print(f"Error: Log directory not found: {args.log_dir}")
        sys.exit(1)
    
    plot_training_curves(args.log_dir, args.output)


if __name__ == '__main__':
    main()
