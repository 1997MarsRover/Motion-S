# gradio interface for the sign language motion generation model

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import tempfile
import gradio as gr
import numpy as np
from transformer.generate import generate_motion as gen_motion, load_models
from scripts.visualize_motion import visualize_npy_to_mp4

# Load models once at startup
transformer, vq_model, _ = load_models(
    transformer_path="transformer_checkpoints/best_model.pth",
    vq_path="models/rvq_vae_best.pth",
    device="cuda"
)
norm_data = np.load("data/motion-s_feats/normalization.npz")
MEAN = norm_data['mean']
STD = norm_data['std']


def text_to_motion_video(text, duration_seconds, view_mode, camera_angle):
    """Generate sign language motion video from text."""
    # Convert duration to tokens (30 fps, 4x downsampling = 7.5 tokens/sec)
    tokens = int(duration_seconds * 7.5)
    tokens = max(10, min(tokens, 200))  # Clamp to reasonable range
    
    motions = gen_motion(
        texts=[text],
        transformer=transformer,
        vq_model=vq_model,
        mean=MEAN,
        std=STD,
        motion_lengths=[tokens],
        timesteps=10,
        cond_scale=4.0,
        temperature=1.0,
        device="cuda"
    )
    
    # Map view mode to focus_joints
    view_map = {
        "Full Body": None,
        "Both Hands (zoomed)": "both_hands",
        "Fingers Only": "fingers",
        "Upper Body": "upper_body",
        "Left Hand": "left_hand",
        "Right Hand": "right_hand",
    }
    focus = view_map.get(view_mode, None)
    
    # Map camera angle
    angle_map = {
        "Auto (tracking)": None,
        "Front": "front",
        "Side": "side",
        "3/4 View": "three_quarter",
        "Top Down": "top",
    }
    fixed_view = angle_map.get(camera_angle, None)
    
    # Save motion to temp .npy file and visualize
    with tempfile.NamedTemporaryFile(suffix=".npy", delete=False) as f:
        np.save(f.name, motions[0])
        output_path = visualize_npy_to_mp4(
            f.name, 
            "generated_motion.mp4",
            focus_joints=focus,
            fixed_view=fixed_view,
            hand_point_size=5  # Smaller points for clearer finger visibility
        )
    
    return str(output_path)


gr.Interface(
    fn=text_to_motion_video,
    inputs=[
        gr.Textbox(label="Text prompt", placeholder="Describe the sign language motion..."),
        gr.Slider(minimum=2, maximum=20, value=5, step=0.5, label="Duration (seconds)"),
        gr.Dropdown(
            choices=["Full Body", "Both Hands (zoomed)", "Fingers Only", "Upper Body", "Left Hand", "Right Hand"],
            value="Full Body",
            label="View Mode"
        ),
        gr.Dropdown(
            choices=["Auto (tracking)", "Front", "Side", "3/4 View", "Top Down"],
            value="Auto (tracking)",
            label="Camera Angle"
        )
    ],
    outputs=gr.Video(label="Generated Motion"),
    title="Sign Language Motion Generation",
    description="Generate sign language motion from text descriptions. Use 'Both Hands' view to see finger details."
).launch(share=True)