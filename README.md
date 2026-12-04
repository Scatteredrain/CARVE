# CARVE: Cross-Slice Anisotropic Reallocation of Visual Evidence for Efficient 3D Medical Volume Understanding

CARVE is a training-free visual token compression framework for slice-based 3D medical multimodal large language models (MLLMs). It sits between the frozen vision encoder and the frozen projector, and casts token reduction as budget-constrained 2.5D allocation: a single visual budget is divided anisotropically across the depth and in-plane axes, so recurring anatomy is summarized by a compact spatial scaffold while localized, depth-varying evidence is retrieved from the full volume. CARVE requires neither retraining nor any modification to the underlying medical MLLM.

**Paper:** [arXiv:2608.04515](https://arxiv.org/abs/2608.04515)

At a 20% target keep ratio on Hulu-Med-7B, CARVE removes roughly 80% of the visual tokens, leads all compression baselines on every AMOS-MM report-generation metric with 6.2 points higher relative retention than the strongest baseline, and preserves 98.1% of full-token performance across three VQA benchmarks.

## Scaling Analysis

![Scaling analysis of slice-based 3D medical VLMs on AMOS-MM VQA](assets/figure2_scaling.png)

*Figure 2: Scaling analysis of slice-based 3D medical VLMs on AMOS-MM VQA. (a) Accuracy across slice-resolution combinations, with bubble size denoting slice count; in-plane resolution helps more than added slices at comparable budgets. (b) Accuracy against latency, peak memory, and estimated TFLOPs. (c) Adjacent-slice feature correlation at aligned local positions and in global slice means.*

A moderate 32×512×512 input already produces about 10,367 visual tokens on Hulu-Med-7B, yet adding more tokens yields diminishing returns: accuracy saturates while latency, peak memory, and estimated TFLOPs keep rising. At comparable token budgets, improving in-plane resolution is more effective than adding slices, and adjacent slices remain highly correlated in feature space. The bottleneck is therefore not merely sequence length, but how the budget is distributed along the anisotropic volume axes.

## Highlights

- **Anisotropic 2.5D allocation.** Adaptive depth windows coordinate how one budget is split between intra-slice anchors and global inter-slice retrieval.
- **Complementary evidence branches.** Representative-slice anchors provide a spatial scaffold, while residual-guided retrieval keeps localized deviations from anywhere in the volume.
- **Training-free and pre-LLM.** No retraining, no backbone modification; retained tokens keep their 3D position indices for M-RoPE.
- **Strong and transferable efficiency.** Best quality-efficiency frontier among compressed methods, with the highest aggregate retention on every evaluated backbone.

## Method Overview

![Overview of CARVE](assets/figure3_method_overview.png)

*Figure 3: Overview of CARVE. Stage 1 partitions slice features into adaptive depth windows. Stage 2 allocates the budget anisotropically across windows and between the two selection roles. Stage 3 couples intra-slice anchor selection on representative slices with global inter-slice retrieval of dispersed deviations from the full volume. Stage 4 folds eligible remaining tokens into same-window anchors; retained tokens keep their positions before the frozen projector and LLM.*

CARVE operates as a four-stage pipeline at the post-encoder, pre-projector interface:

1. **Adaptive depth windowing** — mean-pooled slice features define the inter-slice change `g_t = 1 - cos(f̄_t, f̄_{t+1})`; slices crossing `μ_g + τ·σ_g` start new feature-continuous windows. Windows define where budgets are allocated and tokens can be folded, but are not slice-pruning units: every slice remains eligible for retrieval.
2. **Anisotropic budget allocation** — for a target budget `K`, a fraction `ρ` is reserved for global inter-slice retrieval (`K_inter = ⌊ρK⌋`) and the remainder (`K_intra = K - K_inter`) is distributed non-uniformly across windows according to normalized change, residual, and window span.
3. **Dual-branch evidence selection** — (a) *Intra-slice anchors*: representative slices are selected by cross-slice similarity, and an H×W token grid is recursively refined with best-first quadtree partitioning scored by intra-block heterogeneity and encoder attention saliency; the highest-attention token in each final block becomes an anchor. (b) *Global inter-slice retrieval*: all non-anchor tokens are scored by a slice-normalized local residual, and greedy selection with 3D-NMS in physical coordinates keeps strong but spatially dispersed deviations.
4. **Window-local token folding** — remaining eligible tokens are merged into their nearest anchor within the same window through similarity-weighted aggregation. Retrieved tokens bypass folding and remain independent; all retained tokens preserve their 3D positions before the frozen projector and LLM.

## Results

![Quality-latency trade-off on AMOS-MM report generation](assets/figure1_quality_latency.png)

*Figure 1: Quality–latency trade-off on AMOS-MM report generation with Hulu-Med-7B at a 20% target keep ratio. Labels give the retained visual token count (#Tok) per volume; quality averages relative retention over the four report metrics (ROUGE-1, ROUGE-L, METEOR, BERTScore). CARVE establishes the strongest quality–efficiency frontier among compressed methods.*

At a 19.3% realized keep ratio on Hulu-Med-7B, CARVE ranks first among compressed methods on all four AMOS-MM report metrics and their aggregate (87.07% vs. 80.89% relative retention for the best baseline), running at 6.10 s versus 9.21 s for the uncompressed Full model. Across 3D-RAD and M3D-VQA it retains 96.97% and 99.08% of full-token performance, and it achieves the highest aggregate retention on all three evaluated transfer backbones (mean rank 2.42 across 18 backbone–track combinations).

## Installation

```bash
# Clone the repository
git clone https://github.com/Scatteredrain/CARVE.git
cd CARVE

# Install in editable mode
pip install -e .

# Optional: BERTScore
pip install -e ".[dev]"

# Download NLTK data for metrics
python -c "import nltk; nltk.download('wordnet'); nltk.download('punkt_tab')"
```

### Requirements

- Python >= 3.10
- PyTorch >= 2.4.0
- Flash Attention >= 2.5.0
- Transformers >= 4.51.2

## Quick Start

CARVE needs three environment variables:

| Variable | Description |
|----------|-------------|
| `CARVE_HULUMED_7B_MODEL_PATH` | Path to Hulu-Med-7B model weights |
| `CARVE_AMOSMM_IMAGE_ROOT` | AMOS-MM image directory |
| `CARVE_AMOSMM_REPORT_MANIFEST` | AMOS-MM report manifest JSON |

Build `examples/env/my.env` from the templates and fill in your local paths:

```bash
cp examples/env/model_paths.env examples/env/my.env
cat examples/env/dataset_paths.env >> examples/env/my.env
# Edit examples/env/my.env with your local paths, then run:

source examples/env/my.env

# AMOS-MM report generation with CARVE on Hulu-Med-7B
bash scripts/run_carve.bash
```

Dataset manifests are not redistributed with this repository. Build the manifest from the official AMOS-MM release and point `CARVE_AMOSMM_REPORT_MANIFEST` to your local copy.

Set `METHODS=carve_fast` to use the vectorized selector variant.

## Output Format

Results are saved to `runs_main/<run_name>/<method>/`:

- `summary.json` — aggregated metrics across all samples
- `results.jsonl` — per-sample predictions and metrics
- `report.md` — human-readable summary

## Citation

If you find CARVE useful, please cite:

```bibtex
@article{yi2026carve,
  title={CARVE: Cross-Slice Anisotropic Reallocation of Visual Evidence for Efficient 3D Medical Volume Understanding},
  author={Yi, Zhenyu and Hu, Qiang and Li, Zhenhao and Zhao, Jiaxuan and Sun, Yusong and Zhang, Lichi},
  journal={arXiv preprint arXiv:2608.04515},
  year={2026}
}
```

## License

This project is licensed under the Apache License 2.0. See [LICENSE](LICENSE) for details.

## Acknowledgments

- [Hulu-Med](https://github.com/Hulu-Med/Hulu-Med) — Medical multimodal LLM backbone
- [vLLM](https://github.com/vllm-project/vllm) — Efficient LLM inference and serving engine