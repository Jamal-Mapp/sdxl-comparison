# SDXL vs SDXL Turbo vs SD3.5 Comparison
A side-by-side comparison of SDXL, SDXL Turbo, and SD3.5 on identical prompts, analyzing generation speed, image quality, and FID scores with visual examples.

This project compares three Stable Diffusion models:

- **SDXL (Stable Diffusion XL)** – High-quality image generation
- **SDXL Turbo** – Optimized for speed
- **SD3.5 (Stable Diffusion 3.5 Large)** – Stability AI's later Stable Diffusion 3.5 model

We generate images from the same set of prompts and analyze:

1. **Generation speed**
2. **Visual quality**
3. **FID (Fréchet Inception Distance) score**

The goal is to highlight trade-offs between speed and quality across models.

---

## Average Generation Speed

| Model      | Avg. Time per Image (s) | Speedup vs SDXL |
|------------|------------------------|----------------|
| SDXL       | 50.12                  | 1x             |
| SDXL Turbo | 3.21                   | 15.6x          |
| SD3.5      | 48.97                  | 1.02x          |

> **Evidence class.** Timings are as reported from the original run over prompts 161–170 (10 prompts). Timing logs and generated images are not stored in this repository, so the values have not been independently recomputed. Timings depend on the GPU used, which is not recorded here.

---

## FID Score

The Fréchet Inception Distance (FID) measures visual quality similarity between SDXL (baseline) and other models.

No FID values are reported in this repository. Two limitations of the FID computed by `src/sdxl_comparison.py` should be noted before any value is reported:

- It produces **one combined score**: SDXL images are used as the "real" set, and the SDXL Turbo and SD3.5 images are pooled as the "fake" set. It does not give a separate FID for each model.
- It uses only 10 images per model, which is far too few for a stable FID estimate.

FID here compares model outputs with SDXL outputs, not with real photographs, so it measures similarity to SDXL rather than image quality in absolute terms.

---

## Setup

You can install dependencies using either **conda** or **pip**:

### Option 1: Conda (recommended for GPU support)

```bash
conda env create -f environment.yml
conda activate sdxl-comparison
```
### Option 2: pip (CPU-only or lightweight setup)

```bash
pip install -r requirements.txt
```

### Configuration

Authenticate with Hugging Face  

This project requires access to the official Stability AI model weights.  
Log in to your Hugging Face account and generate a token.  
Open sdxl_comparison.py and replace:  

```python
hf_token = "YOUR_HUGGINGFACE_TOKEN"
```

---

## Usage

Run the comparison script:

```bash
python src/sdxl_comparison.py
```

The script will:  
- Generate images for each model using the same prompts.  
- Display side-by-side comparisons.  
- Compute the FID (Fréchet Inception Distance) for quality evaluation.  
- Print average generation times and speedup ratios.

View Results  

Images will be saved in:  
sdxl_images/  
sdxl_turbo_images/  
sd3_5_images/

---

## Repository Contents

| File | Description |
|------|-------------|
| `src/sdxl_comparison.py` | Generation, timing, and FID script. |
| `requirements.txt`, `environment.yml` | Dependencies (minimum versions only). |
| `CITATION.cff` | Citation metadata. |
| `LICENSE` | MIT License. |

`configs/experiment.yaml`, `docs/experiment_report.md`, `prompts/prompts_161_170.csv`, and `results/metrics.csv` were empty (1-byte) placeholder files and have been removed from this repository. The prompts are loaded by the script from `Gustavosta/Stable-Diffusion-Prompts` (test split, indices 160–169).
