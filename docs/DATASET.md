# Motion-S: Sign Language Motion Dataset

![License](https://img.shields.io/badge/license-CC%20BY--NC%204.0-blue)
![Version](https://img.shields.io/badge/version-1.0-green)
![Format](https://img.shields.io/badge/format-BVH-orange)

## Overview

**Motion-S** is a comprehensive sign language motion dataset designed for text-to-motion generation research. The dataset contains high-quality 3D motion capture data paired with English sentences and their corresponding sign language glosses, enabling the development of systems that can automatically generate sign language animations from text input.

## Dataset Statistics

| Metric | Value |
|--------|-------|
| **Total Samples** | 11,958 |
| **Total BVH Files** | 67,292 |
| **Total Size** | ~33 GB |
| **Frame Rate** | 24 FPS (0.041667s per frame) |
| **Motion Format** | BVH (Biovision Hierarchy) |

## Data Collection Pipeline

### Motion Capture Technology

The motion data was captured using **Meshcapade's MoCapade** technology, a state-of-the-art markerless motion capture system. MoCapade enables the capture of 3D human motion from any video source without requiring specialized suits or markers, allowing for natural and authentic sign language gesture recording.

**Key features of MoCapade:**
- Markerless motion capture from standard video
- High-fidelity 3D body, hand, and facial motion extraction
- Natural movement preservation without motion artifacts from markers

### SMPL-X Body Model

The captured motions were processed using the **SMPL-X** (SMPL eXpressive) body model, also developed by Meshcapade. SMPL-X is an advanced parametric 3D human body model that provides:

- **Full body articulation**: 22 body joints
- **Detailed hand modeling**: 15 joints per hand (30 total)
- **Facial expressions**: 10 expression parameters
- **Body shape**: 10 shape parameters

SMPL-X is particularly well-suited for sign language as it captures the nuanced hand movements and facial expressions essential for accurate sign representation.

### BVH Conversion

The SMPL-X motion data was converted to the **BVH (Biovision Hierarchy)** format for broad compatibility with animation tools and research frameworks. Each BVH file contains:

- Hierarchical skeletal structure
- Per-frame joint rotation data (168 channels)
- Root translation and orientation

## Dataset Structure

```
dataset/
├── {sample_id}/
│   ├── metadata.txt           # English sentence and gloss
│   ├── {sample_id}.bvh        # Full sentence motion
│   ├── {gloss_1}.bvh          # Motion for individual sign
│   ├── {gloss_2}.bvh          # Motion for individual sign
│   └── ...
├── {sample_id}/
│   └── ...
└── ...
```

### File Descriptions

| File | Description |
|------|-------------|
| `metadata.txt` | Contains the English sentence and corresponding gloss annotation |
| `{sample_id}.bvh` | Complete motion sequence for the full sentence |
| `{gloss}.bvh` | Individual sign motion for each gloss in the sentence |

### Metadata Format

Each `metadata.txt` file contains two lines:

```
SENTENCE: <English sentence>
GLOSS: <Sign language gloss representation>
```

**Example:**
```
SENTENCE: Meet me after class.
GLOSS: ME CLASS FINISH AFTER MEET ME//
```

## Text Data Sources

### English Sentences

The English sentences were sourced from **open-source English corpora**, ensuring:
- Diverse vocabulary and sentence structures
- Natural, everyday language usage
- Varied complexity levels suitable for sign language translation

### Gloss Generation

The sign language glosses were generated using a **fine-tuned Gemma 2 2B model** specifically trained for English-to-gloss conversion. The model was fine-tuned on parallel English-gloss datasets to produce accurate sign language gloss representations.

**Gloss notation conventions:**
- Glosses are written in UPPERCASE
- `//` indicates sentence boundaries
- Individual glosses represent distinct signs
- Word order follows ASL grammar conventions

## Sample Data

### Example 1
| Field | Content |
|-------|---------|
| **Sentence** | "Is Esperanto a joke, or a serious option?" |
| **Gloss** | `JOKES OR SERIOUS OPTION?` |
| **BVH Files** | `3425394.bvh`, `jokingly.bvh`, `or.bvh`, `serious.bvh`, `option.bvh` |

### Example 2
| Field | Content |
|-------|---------|
| **Sentence** | "My mom likes my brother more than me." |
| **Gloss** | `MY MOM LIKE MY BROTHER MORE ME//` |
| **BVH Files** | `3419611.bvh`, `my.bvh`, `mom.bvh`, `like.bvh`, `brother.bvh`, `more.bvh`, `me.bvh` |

### Example 3
| Field | Content |
|-------|---------|
| **Sentence** | "This is a really good boat." |
| **Gloss** | `THIS BOAT GOOD//` |
| **BVH Files** | `3419975.bvh`, `this.bvh`, `boat.bvh`, `Good.bvh` |

## BVH File Format

Each BVH file follows the standard Biovision Hierarchy format:

```
HIERARCHY
MOTION
Frames: <number_of_frames>
Frame Time: 0.041667
<frame_data>
```

**Motion data structure:**
- 168 floating-point values per frame
- First 39 channels: root position and upper body joints
- Remaining channels: arm, hand, and finger articulations

**Frame timing:**
- Frame Time: 0.041667 seconds (~24 FPS)
- Variable frame counts based on sign duration (typically 100-500 frames)

## Intended Use Cases

This dataset is designed for:

1. **Text-to-Motion Generation**: Training models to generate sign language animations from text
2. **Sign Language Synthesis**: Creating realistic sign language avatars
3. **Motion Understanding**: Analyzing sign language motion patterns
4. **Translation Systems**: Building English to sign language translation pipelines
5. **Accessibility Research**: Developing tools for deaf and hard-of-hearing communities

## Competition Task

Participants in the Kaggle competition will use this dataset to:

1. **Train motion generation models** that produce realistic sign language motions from text input
2. **Develop tokenization strategies** for efficient motion representation
3. **Build end-to-end pipelines** from text → gloss → motion

## Data Splits

| Split | Samples | Usage |
|-------|---------|-------|
| Train | TBD | Model training |
| Validation | TBD | Hyperparameter tuning |
| Test | TBD | Final evaluation (held out) |

## Evaluation Metrics

Models will be evaluated on:
- **FID (Fréchet Inception Distance)**: Motion quality and realism
- **Diversity**: Variety in generated motions
- **Multimodality**: Different valid interpretations
- **Semantic Accuracy**: Alignment with input text

## Citation

If you use this dataset in your research, please cite:

```bibtex
@dataset{motion_s_2024,
  title={Motion-S: Sign Language Motion Dataset},
  author={Signvrse Team},
  year={2024},
  publisher={Kaggle},
  url={https://www.kaggle.com/datasets/motion-s}
}
```

## Acknowledgments

- **Meshcapade** for MoCapade motion capture technology and SMPL-X body model
- **Google** for the Gemma 2 model used in gloss generation
- Open-source English corpus contributors

## License

This dataset is released under the **Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0)** license.

---

*For questions or issues, please open a discussion in the competition forum.*

