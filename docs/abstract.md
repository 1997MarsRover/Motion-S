# Motion-S: Hierarchical Text-to-Motion Generation for Sign Language Accessibility

## Paper Abstract

**Semantic-Driven Sign Motion Generation via Hierarchical Discrete Tokenization and Masked Transformers**

### Abstract

Sign language is the primary mode of communication for over 70 million deaf and hard-of-hearing individuals worldwide, yet there remains a critical gap in automated text-to-sign translation systems capable of generating fluid, culturally authentic 3D sign language animations. We present Motion-S, a novel framework for text-driven sign language motion generation that addresses this accessibility challenge through a hierarchical generative modeling approach. Our system introduces three key contributions:

First, we develop a comprehensive motion processing pipeline that transforms raw BVH (Biovision Hierarchy) motion capture data into compact, semantically meaningful representations. We extract D-Pose features comprising 6D orthonormal rotations, root-invariant joint positions, joint velocities, and foot contact signals, producing a 668-dimensional feature vector per frame that preserves the fine-grained articulatory details essential for accurate sign language expression.

Second, we propose a Residual Vector Quantization Variational Autoencoder (RVQ-VAE), inspired by the MoMask framework, that encodes continuous motion sequences into discrete, hierarchical tokens. Our six-layer quantization scheme—consisting of one base layer capturing coarse motion structure and five residual layers progressively encoding fine-grained refinements—achieves high reconstruction fidelity while compressing motion sequences by a factor of 4× temporally. This tokenized representation enables efficient training and generation of sign motions with significantly reduced computational requirements.

Third, we introduce a two-stage transformer architecture for text-conditioned motion generation: (1) a Masked Transformer that generates base-layer motion tokens from glossified text input through iterative masked token prediction, employing classifier-free guidance for improved semantic alignment; and (2) a Residual Transformer that autoregressively predicts residual-layer tokens conditioned on previously generated layers, enabling hierarchical refinement of motion quality.

We validate Motion-S on the Motion-S Dataset, a curated corpus of 11,958 professionally captured sign language sequences from Kenyan Sign Language (KSL), representing the first large-scale tokenized sign language motion dataset designed for generative modeling. We evaluate using motion reconstruction metrics (MSE, MAE, RMSE) alongside industry-standard generative metrics including Fréchet Inception Distance (FID) for distribution similarity, R-Precision (Top-1/2/3) for text-motion retrieval accuracy, Diversity for motion variation, and Matching Score for semantic alignment. Our experiments demonstrate that the hierarchical approach significantly outperforms flat token prediction baselines across these metrics.

Our framework addresses key challenges in sign language generation including: (a) the unique spatial-visual grammar of sign languages that differs fundamentally from spoken language structure; (b) the need for precise full-body and hand articulation coordination; and (c) the requirement for smooth inter-sign transitions that maintain fluency. By representing sign motions as discrete tokens organized hierarchically, Motion-S bridges the gap between natural language processing and 3D motion synthesis, enabling applications in real-time sign language translation, accessibility tools, educational technology, and virtual avatar systems.

The contributions of this work establish a foundation for advancing accessible AI for deaf communities while demonstrating the effectiveness of hierarchical discrete representations for complex motion generation tasks.

---

### Keywords

Sign Language Generation, Text-to-Motion, Residual Vector Quantization, Masked Transformers, Accessibility AI, Motion Capture, BVH Processing, Kenyan Sign Language (KSL), Hierarchical Generation, 3D Avatar Animation, FID, R-Precision

---

### Highlights

- **Novel Pipeline**: End-to-end framework from raw BVH motion capture to generated sign language animations
- **Hierarchical Tokenization**: MoMask-inspired 6-layer RVQ-VAE with 4× temporal compression
- **Two-Stage Generation**: Masked Transformer for base motion + Residual Transformer for hierarchical refinement
- **Comprehensive Evaluation**: FID, R-Precision, Diversity, Matching Score, and motion reconstruction metrics
- **Accessibility Impact**: Directly applicable to real-time sign language translation for 70M+ deaf individuals globally

---

### Paper Information

**Proposed Venue**: ACL, EMNLP, NeurIPS, or CVPR (Accessibility/Human-Computer Interaction track)

**Authors**: Anthony Marugu and Signvrse Team

**Affiliations**: Signvrse

---

## Extended Abstract (For Poster/Workshop Submission)

Communication accessibility for deaf and hard-of-hearing individuals remains a significant global challenge. While recent advances in neural machine translation have dramatically improved spoken language translation, sign language—a spatial-visual language fundamentally different from spoken languages—has received comparatively limited attention in the machine learning community.

We present Motion-S, a complete framework for generating 3D sign language motion sequences from natural language text. Our approach first converts raw motion capture data in BVH format into a compact 668-dimensional pose representation capturing:
- Root motion (angular velocity, linear velocity, height)
- Joint rotations (52 joints × 6D continuous representation)
- Root-invariant positions (52 joints × 3D)
- Joint velocities (52 joints × 3D)
- Foot contact signals (4D binary)

We then train a Residual Vector Quantization VAE (RVQ-VAE) to encode these continuous motion features into discrete tokens organized in a six-layer hierarchy, where the base layer captures gross motor structure and residual layers progressively encode fine details including hand shapes and transitions.

For generation, we employ a two-stage transformer architecture. The Masked Transformer first generates base-layer tokens from glossified text—text converted to sign language grammar structure (e.g., "I am going to the store" → "ME STORE GO")—using iterative masked prediction with classifier-free guidance. The Residual Transformer then refines these predictions by autoregressively generating residual layers conditioned on previous layers. The complete token sequence is decoded through our RVQ-VAE decoder to produce the final 3D motion.

We evaluate on the Motion-S dataset comprising 11,958 KSL sequences using comprehensive metrics:
- **Motion Quality**: MSE, MAE, RMSE on reconstructed/generated motions
- **Distribution Similarity**: FID (Fréchet Inception Distance)
- **Semantic Alignment**: R-Precision (Top-1/2/3), Matching Score
- **Generation Diversity**: Diversity, Multimodality

Our work represents a significant step toward practical AI systems that can bridge communication gaps for deaf communities worldwide.

---

*Note: This abstract emphasizes the technical contributions (BVH processing, RVQ-VAE, hierarchical transformers) while highlighting the social impact and accessibility applications. It is suitable for submission to top-tier venues in NLP, Computer Vision, or AI for Social Good tracks.*
