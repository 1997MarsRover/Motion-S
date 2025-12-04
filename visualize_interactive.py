#!/usr/bin/env python3
"""
Interactive RVQ-VAE Motion Visualizer

Usage:
    python visualize_interactive.py \
        --model_path models/rvq_vae_best.pth \
        --input_npy data/motion-s_feats/01_01.npy \
        --bvh_path data/motion-s/01_01.bvh

Controls:
    SPACE : Toggle Play/Pause
    LEFT  : Previous Frame (when paused)
    RIGHT : Next Frame (when paused)
    SLIDER: Scrub through timeline
"""

import argparse
import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button
import matplotlib.gridspec as gridspec
from mpl_toolkits.mplot3d import Axes3D

# Import project modules
from encoder_rvq_vae import load_rvq_vae
from tools.quaternion import qrot_np, qinv_np

# Try to import pymotion
try:
    from pymotion.io.bvh import BVH
    PYMOTION_AVAILABLE = True
except ImportError:
    PYMOTION_AVAILABLE = False
    print("Warning: pymotion not found. BVH parsing might be limited.")


class MotionReconstructor:
    """
    Handles the conversion of Feature Vectors (N, D) -> 3D Joint Positions (N, J, 3).
    (Same logic as previous version, ensuring consistency with training pipeline)
    """
    def __init__(self, bvh_path, device='cuda'):
        self.bvh_path = bvh_path
        self.device = device
        self.parents = None
        self.offsets = None
        self.joint_names = None
        self.num_joints = 0
        self._load_structure()

    def _load_structure(self):
        if not PYMOTION_AVAILABLE:
            raise ImportError("pymotion is required to parse the BVH hierarchy.")
        
        bvh = BVH()
        bvh.load(self.bvh_path)
        _, _, parents, offsets, _, _ = bvh.get_data()
        
        self.parents = parents
        self.offsets = offsets
        self.joint_names = bvh.data['names']
        self.num_joints = len(self.joint_names)
        print(f"Loaded skeleton: {self.num_joints} joints.")

    def features_to_positions(self, features):
        """Convert (N, D) features -> (N, J, 3) global positions."""
        N = features.shape[0]
        
        # 1. Recover Root
        rot_vel = features[:, 0:1] 
        r_rot_ang = np.cumsum(rot_vel / 2.0, axis=0) # Integrate angular velocity
        r_rot_quat = np.zeros((N, 4))
        r_rot_quat[:, 0] = np.cos(r_rot_ang[:, 0]) # w
        r_rot_quat[:, 2] = np.sin(r_rot_ang[:, 0]) # y (vertical axis rotation)

        # Linear Velocity (X, Z) in local frame
        l_velocity = features[:, 1:3] 
        r_pos = np.zeros((N, 3))
        r_pos[1:, [0, 2]] = l_velocity[:-1]
        
        # Rotate velocity to global and integrate
        r_pos = qrot_np(qinv_np(r_rot_quat), r_pos)
        r_pos = np.cumsum(r_pos, axis=0)
        r_pos[:, 1] = features[:, 3] # Set Y height

        # 2. Recover RIC
        # Infer joint count from features if necessary
        inferred_j = (features.shape[1] - 8) // 12
        j_to_use = self.num_joints if inferred_j == self.num_joints else inferred_j
        
        start_ric = 4 + (j_to_use * 6)
        end_ric = start_ric + (j_to_use * 3)
        
        ric_data = features[:, start_ric:end_ric]
        ric_positions = ric_data.reshape(N, j_to_use, 3)

        # 3. Global Positions = (RIC * RootRot) + RootPos
        # Expand quat for broadcasting
        r_rot_quat_exp = np.repeat(r_rot_quat[:, np.newaxis, :], j_to_use, axis=1)
        
        # Inverse rotation to go from Local Facing -> Global
        global_positions = qrot_np(qinv_np(r_rot_quat_exp), ric_positions)
        
        # Add root offset
        global_positions[:, :, 0] += r_pos[:, 0:1]
        global_positions[:, :, 2] += r_pos[:, 2:3]
        
        return global_positions


class InteractiveVisualizer:
    def __init__(self, parents, pos_gt, pos_pred, fps=20):
        self.parents = parents
        # Downsample for display performance if needed
        self.pos_gt = pos_gt
        self.pos_pred = pos_pred
        self.num_frames = pos_gt.shape[0]
        self.fps = fps
        self.current_frame = 0
        self.is_playing = True
        
        # Bone connections for plotting
        self.bones = [(p, i) for i, p in enumerate(parents) if p != -1]
        
        # Calculate bounds for static axis
        all_pos = np.concatenate([pos_gt, pos_pred], axis=0)
        self.min_vals = np.min(all_pos, axis=(0, 1))
        self.max_vals = np.max(all_pos, axis=(0, 1))
        
        self._setup_ui()

    def _setup_ui(self):
        # Create Figure
        self.fig = plt.figure(figsize=(16, 8))
        gs = gridspec.GridSpec(2, 3, height_ratios=[10, 1], bottom=0.15)
        
        # 3D Axes
        self.ax_gt = self.fig.add_subplot(gs[0, 0], projection='3d')
        self.ax_pred = self.fig.add_subplot(gs[0, 1], projection='3d')
        self.ax_overlay = self.fig.add_subplot(gs[0, 2], projection='3d')
        self.axes = [self.ax_gt, self.ax_pred, self.ax_overlay]
        
        # UI Axes (Slider & Button)
        ax_slider = plt.axes([0.2, 0.05, 0.5, 0.03], facecolor='lightgoldenrodyellow')
        ax_button = plt.axes([0.8, 0.05, 0.1, 0.04])
        
        # Widgets
        self.slider = Slider(ax_slider, 'Frame', 0, self.num_frames - 1, valinit=0, valstep=1)
        self.btn_play = Button(ax_button, 'Pause')
        
        # Events
        self.slider.on_changed(self._on_slider_change)
        self.btn_play.on_clicked(self._toggle_play)
        self.fig.canvas.mpl_connect('key_press_event', self._on_key_press)
        
        # Setup Timer for playback
        self.timer = self.fig.canvas.new_timer(interval=1000/self.fps)
        self.timer.add_callback(self._on_timer)
        self.timer.start()

    def _init_axes(self):
        titles = ["Ground Truth", "Reconstruction", "Overlay (Blue=GT, Red=Rec)"]
        for i, ax in enumerate(self.axes):
            ax.clear()
            ax.set_title(titles[i])
            # Set fixed bounds to prevent jitter
            ax.set_xlim(self.min_vals[0]-0.5, self.max_vals[0]+0.5)
            # Map Z-up (Matplotlib) vs Y-up (Data) visually if needed
            # Here we assume data is Y-up, so we map Data Y -> Plot Z
            ax.set_ylim(self.min_vals[2]-0.5, self.max_vals[2]+0.5) # Depth
            ax.set_zlim(self.min_vals[1], self.max_vals[1]+0.5)     # Height
            ax.set_xlabel('X')
            ax.set_ylabel('Z')
            ax.set_zlabel('Y')

    def _draw_skeleton(self, ax, pos, color, alpha=1.0, linewidth=2):
        for p_idx, c_idx in self.bones:
            # Data is (X, Y, Z). Plot as (X, Z, Y) to look upright in Matplotlib
            xs = [pos[p_idx, 0], pos[c_idx, 0]]
            ys = [pos[p_idx, 2], pos[c_idx, 2]] # Depth mapped to Y
            zs = [pos[p_idx, 1], pos[c_idx, 1]] # Height mapped to Z
            ax.plot(xs, ys, zs, color=color, alpha=alpha, linewidth=linewidth)

    def update(self):
        self._init_axes()
        
        # 1. Ground Truth (Blue)
        self._draw_skeleton(self.ax_gt, self.pos_gt[self.current_frame], 'blue')
        
        # 2. Reconstruction (Red)
        self._draw_skeleton(self.ax_pred, self.pos_pred[self.current_frame], 'red')
        
        # 3. Overlay
        self._draw_skeleton(self.ax_overlay, self.pos_gt[self.current_frame], 'blue', alpha=0.3)
        self._draw_skeleton(self.ax_overlay, self.pos_pred[self.current_frame], 'red', alpha=0.8)
        
        self.fig.suptitle(f"Frame: {self.current_frame}/{self.num_frames}", fontsize=14)
        self.fig.canvas.draw_idle()

    def _on_timer(self):
        if self.is_playing:
            self.current_frame = (self.current_frame + 1) % self.num_frames
            self.slider.set_val(self.current_frame) # This triggers _on_slider_change
    
    def _on_slider_change(self, val):
        self.current_frame = int(val)
        # Stop playing if user drags slider manually
        # (Optional: can keep playing if desired, but stopping usually feels better)
        # self.is_playing = False 
        # self.btn_play.label.set_text('Play')
        self.update()

    def _toggle_play(self, event=None):
        self.is_playing = not self.is_playing
        self.btn_play.label.set_text('Pause' if self.is_playing else 'Play')

    def _on_key_press(self, event):
        if event.key == ' ':
            self._toggle_play()
        elif event.key == 'right':
            self.is_playing = False
            self.btn_play.label.set_text('Play')
            self.current_frame = min(self.current_frame + 1, self.num_frames - 1)
            self.slider.set_val(self.current_frame)
        elif event.key == 'left':
            self.is_playing = False
            self.btn_play.label.set_text('Play')
            self.current_frame = max(self.current_frame - 1, 0)
            self.slider.set_val(self.current_frame)

    def show(self):
        plt.show()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True, help="Path to trained .pth model")
    parser.add_argument("--input_npy", type=str, required=True, help="Path to input .npy motion file")
    parser.add_argument("--bvh_path", type=str, required=True, help="Path to reference .bvh file for skeleton hierarchy")
    args = parser.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    # 1. Load Model
    print("Loading Model...")
    model, config = load_rvq_vae(args.model_path, device)
    
    # 2. Data Processing
    print(f"Loading Motion from {args.input_npy}...")
    raw_motion = np.load(args.input_npy)
    
    # Normalize (Simple local normalization)
    mean = np.mean(raw_motion, axis=0)
    std = np.std(raw_motion, axis=0) + 1e-8
    norm_motion = (raw_motion - mean) / std
    
    # Inference
    x = torch.from_numpy(norm_motion.T).float().unsqueeze(0).to(device)
    model.eval()
    with torch.no_grad():
        # Handle padding for downsampling
        pad = 0
        if x.shape[-1] % model.downsampling_ratio != 0:
            pad = model.downsampling_ratio - (x.shape[-1] % model.downsampling_ratio)
            x = torch.nn.functional.pad(x, (0, pad))
        
        recon_x, _, _ = model(x, return_tokens=True)
        if pad > 0:
            recon_x = recon_x[..., :-pad]
            
    recon_np = recon_x.squeeze(0).cpu().numpy().T
    recon_denorm = (recon_np * std) + mean
    
    # 3. Skeleton Reconstruction
    print("Reconstructing Skeletons...")
    reconstructor = MotionReconstructor(args.bvh_path, device)
    pos_gt = reconstructor.features_to_positions(raw_motion)
    pos_pred = reconstructor.features_to_positions(recon_denorm)
    
    # 4. Launch Interactive Visualizer
    print("\nLaunching Visualizer...")
    print("Commands: [Space]: Play/Pause | [Left/Right]: Step Frames")
    
    viz = InteractiveVisualizer(reconstructor.parents, pos_gt, pos_pred)
    viz.show()

if __name__ == "__main__":
    main()