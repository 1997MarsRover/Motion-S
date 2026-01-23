# Motion-S: Hierarchical Text-to-Motion Generation for Sign Language Accessibility

**Build a model that translates text into realistic 3D sign language animations.**

---

## Join Competition

Communication is a fundamental human right—but for over 70 million deaf individuals worldwide, the digital divide remains vast. Can your model help bridge it?

Before we can make AI truly accessible, we first need to teach machines to *sign*. You'll work with professionally captured sign language motion data to train a model that generates fluid, culturally authentic 3D gestures—one of the most challenging and impactful problems in accessibility technology.

---

## Description

Sign language is not simply "written language performed with hands." It's a complete, natural language with its own grammar, syntax, and rich cultural identity—one that unfolds in three-dimensional space through time. For the 70+ million deaf and hard-of-hearing individuals globally, sign language is their primary mode of communication. Yet the AI tools we build rarely speak their language.

In this competition, you'll build a model that generates realistic sign language motion sequences from glossified text input. Unlike previous motion generation challenges, this task requires understanding the unique spatial-visual grammar of sign language while producing animations fluid enough for real-world 3D avatars.

**The challenge is multifold:**
- Sign languages have fundamentally different grammatical structures than spoken languages
- Movements must be precise yet natural—hands, face, and body working in concert
- Transitions between signs must flow smoothly while preserving meaning
- The same sentence can be signed in multiple valid ways

Current automated translation systems struggle with all of these. They produce motions that are stilted, unnatural, or miss the cultural nuances that make sign language come alive. The deaf community deserves better.

**Your model's job:** Take glossified text (text restructured into sign language grammar) and predict sequences of hierarchical motion tokens that can be decoded into fluid 3D avatar animations. Get this right, and you'll help create tools that could transform how millions of people access information, entertainment, and human connection.

Your efforts could enable real-time sign language translation for live events, educational content made accessible at scale, and virtual assistants that truly communicate with deaf users. Technologies that should have existed years ago—until now.

Let's build them, one sign at a time.

---

## What is Glossification?

Glossification is the process of converting natural language into sign language grammar. Sign languages don't follow spoken language word order—they have their own linguistic rules:

| Natural English | Glossified (Sign Grammar) |
|-----------------|---------------------------|
| "I am going to the store tomorrow" | `ME GO STORE TOMORROW` |
| "The cat is sleeping on the bed" | `CAT SLEEP BED ON` |
| "What time is the meeting?" | `MEETING TIME WHAT` |
| "I don't understand" | `ME UNDERSTAND NOT` |

Key principles:
- **Subject-Object-Verb** (SOV) structure is common
- Articles ("the", "a") are typically omitted
- Question words often appear at sentence end
- Time markers placed at sentence boundaries

Your model receives glossified text and must generate the corresponding motion tokens.

---

## Dataset Description

The dataset includes professionally captured 3D sign language motion sequences from **Kenyan Sign Language (KSL)**, representing one of the first large-scale tokenized sign language motion datasets designed for generative modeling.

### Motion-S Dataset Statistics

| Metric | Value |
|--------|-------|
| **Total Samples** | 11,958+ sequences |
| **Total BVH Files** | 67,292 |
| **Total Size** | ~33 GB |
| **Frame Rate** | 24 FPS |
| **Motion Format** | BVH (Biovision Hierarchy) |

### Motion Capture Technology

Motion data was captured using **Meshcapade's MoCapade**—a state-of-the-art markerless motion capture system that extracts 3D human motion from video without requiring specialized suits. Motions are processed using the **SMPL-X** body model, which provides:
- Full body articulation (22 body joints)
- Detailed hand modeling (30 finger joints)
- Facial expressions (10 expression parameters)

### Hierarchical Tokenization

Raw motion data is transformed into compact, hierarchical discrete tokens using a **Residual Vector Quantization VAE (RVQ-VAE)**:

```
Input Glossified Text: "ME GO STORE TOMORROW"
                ↓
Output Token Hierarchy:
    Base Layer:    [342, 127, 891, 445, 223, 156, 789]  ← Coarse motion structure
    Residual L1:   [89, 234, 567, 123, 445, 678, 234]   ← Primary refinements
    Residual L2:   [12, 67, 234, 89, 156, 234, 67]      ← Hand details
    Residual L3:   [45, 123, 67, 234, 67, 123, 89]      ← Facial expressions
    Residual L4:   [78, 234, 123, 67, 234, 89, 156]     ← Body adjustments
    Residual L5:   [23, 67, 89, 234, 123, 67, 234]      ← Fine-grained details
```

The base layer captures gross motor structure while residual layers progressively encode fine details. This 6-layer hierarchy with 512 tokens per codebook enables:
- **4× temporal compression** (30fps → 7.5 tokens/second)
- **>95% reconstruction accuracy**
- **3D animation-ready output**

### Data Structure

Each sample includes:

```json
{
  "sequence_id": "KSL_GREETING_001",
  "natural_text": "Hello, how are you today?",
  "glossified_text": "HELLO HOW YOU TODAY",
  "motion_tokens": {
    "base_layer": [342, 127, 891, ...],
    "residual_layers": [[...], [...], [...], [...], [...]]
  },
  "sequence_metadata": {
    "duration_ms": 3200,
    "sign_count": 4,
    "complexity_level": "intermediate"
  }
}
```

---

## Evaluation

This competition uses a **weighted composite score** combining motion quality, text alignment, and generation diversity. See the evaluation notebook for implementation details.

### Leaderboard Formula (Higher is Better)

```
Score = 0.25 × FID_norm + 0.35 × R_Precision_norm + 0.25 × Matching_norm + 0.15 × Diversity_norm
```

All metrics are computed in a **learned feature space**, making them semantically meaningful.

### Metric Summary

| Metric | Weight | Direction | What It Measures |
|--------|--------|-----------|------------------|
| **FID** | 25% | ↓ Lower is better | Distribution similarity to real motions |
| **R-Precision (Top-3)** | 35% | ↑ Higher is better | Text-motion retrieval accuracy |
| **Matching Score** | 25% | ↓ Lower is better | Semantic alignment between text and motion |
| **Diversity** | 15% | ↑ Higher is better | Variance across generated motions |

### What Each Metric "Sees"

| Error Pattern | FID | R-Precision | Diversity |
|---------------|-----|-------------|-----------|
| Unnatural motions | ↓ Penalized | May be fine | May be fine |
| Wrong signs for text | May be fine | ↓ Penalized | May be fine |
| Repetitive outputs (mode collapse) | May be fine | May be fine | ↓ Penalized |
| Jerky transitions | ↓ Penalized | May be fine | May be fine |

### Submission File

You must submit predicted motion tokens for each test sequence. Each submission should include:
- Base layer token predictions
- Residual layer token predictions (all 5 layers)
- Sequence length predictions

Format: CSV with columns `sequence_id`, `base_tokens`, `residual_1`, ..., `residual_5`

---

## Timeline

| Milestone | Date |
|-----------|------|
| **Start Date** | TBD |
| **Phase 1: Base Layer** | Weeks 1-4 |
| **Phase 2: Hierarchical Generation** | Weeks 5-8 |
| **Phase 3: End-to-End** | Weeks 9-11 |
| **Entry Deadline** | 1 week before close |
| **Team Merger Deadline** | 1 week before close |
| **Final Submission Deadline** | Week 12 |

All deadlines are at 11:59 PM UTC unless otherwise noted.

---

## Prizes

| Place | Prize |
|-------|-------|
| 🥇 1st | $15,000 |
| 🥈 2nd | $10,000 |
| 🥉 3rd | $7,500 |
| 4th | $5,000 |
| 5th | $2,500 |

**Total Prize Pool: $40,000**

*10% of all prizes donated to KSL education programs via Kenya Association of the Deaf (KAD)*

---

## Code Requirements

Submissions to this competition must be made through Notebooks. For the "Submit" button to be active after a commit:

- **CPU Notebook** ≤ 9 hours run-time
- **GPU Notebook** ≤ 9 hours run-time
- Internet access disabled during inference
- Freely & publicly available external data is allowed, including pre-trained models
- Submission file must be named `submission.csv`

---

## Practical Tips for Competitors

### Optimize for R-Precision First

R-Precision has the highest weight (35%). Focus on:
- Strong text conditioning in your model
- Classifier-free guidance during generation
- Quality text encoders (CLIP-based recommended)

### Don't Sacrifice Diversity

A model with excellent FID but low diversity (mode collapse) will score poorly:
- Use proper temperature sampling
- Don't over-fit to common signs
- Ensure varied training data augmentation

### Common Pitfalls

| Pitfall | Symptom | Solution |
|---------|---------|----------|
| Mode collapse | High FID, Low Diversity | Add diversity loss, increase temperature |
| Ignoring text | Low R-Precision | Stronger text conditioning, guidance |
| Overfitting | Good train, poor test | Data augmentation, regularization |
| Length mismatch | Artifacts at boundaries | Proper length handling, padding |

### Suggested Hyperparameters

| Parameter | Recommended Value |
|-----------|-------------------|
| Classifier-free guidance scale | 4.0 - 7.0 |
| Sampling temperature | 0.9 - 1.0 |
| Number of demasking steps | 10 - 18 |
| Batch size for evaluation | 32 - 64 |

---

## Why This Matters

This isn't just a machine learning competition—it's a step toward communication equity.

**Global Impact:**
- 70+ million deaf individuals could benefit from better translation tools
- Technology advances for 200+ underrepresented sign languages worldwide
- Educational tools made accessible at scale

**Technical Innovation:**
- First competition combining linguistic glossification with hierarchical motion tokenization
- Generated tokens directly drive realistic 3D avatar animation
- Establishes benchmarks for sign language AI

**Cultural Preservation:**
- Advances technology for African sign languages
- Community-validated to ensure cultural authenticity
- Data collected with informed consent and community partnership

The deaf community has waited long enough for AI that speaks their language. Let's build it together.

---

## Data Privacy & Ethics

### Privacy Protection
- All personally identifiable information removed
- Signers provided explicit informed consent
- Community retains rights over cultural representation

### Community Partnership
- Kenya Association of the Deaf (KAD) as official partner
- Cultural review board validates authenticity
- Benefit sharing: 10% of prizes support KSL education

### Balanced Representation
- 50% female, 45% male, 5% non-binary signers
- Equal age distribution (18-65)
- 60% urban, 40% rural representation
- 70% native signers, 30% fluent L2 signers

---

## Citation

If you use this dataset in your research:

```bibtex
@competition{motion_s_kaggle,
  title={Motion-S: Hierarchical Text-to-Motion Generation for Sign Language Accessibility},
  author={Signvrse Team},
  year={2025},
  organization={Signvrse},
  url={https://kaggle.com/competitions/motion-s-sign-language}
}
```

---

## References

1. Guo et al., "MoMask: Generative Masked Modeling of 3D Human Motions" (2023)
2. Zhang et al., "T2M-GPT: Generating Human Motion from Textual Descriptions" (2023)
3. Radford et al., "Learning Transferable Visual Models From Natural Language Supervision" (2021)
4. SMPL-X: Expressive Body Capture, Pavlakos et al., CVPR 2019

---

*For questions about the competition, please visit the Discussion forum.*

**Ready to make AI accessible? Let's go. 🤟**

