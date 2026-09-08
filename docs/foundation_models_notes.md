# Foundation-Model Loading Notes

Reference notes for integrating geospatial / remote-sensing foundation
models into the Almería project. Both of the models documented here were
attempted as Milestone 1 baselines and initially failed because of
loader-fragility issues; these notes capture the *correct* loading
paths for future use (likely Milestone 2).

The pattern with these models: **don't trust the default Hugging Face
AutoModel path.** Each one ships with custom preprocessing logic that
the maintainer organisations wrap in their own toolkits. Going through
those toolkits is the only stable way to load them.

---

## 1. Prithvi (IBM-NASA Geospatial)

The Prithvi family includes Earth Observation (EO) and Weather/Climate
(WxC) models, all maintained by the IBM-NASA Geospatial collaboration.
The current production EO checkpoint is **Prithvi-EO-2.0-300M** (ViT-Large,
~300M parameters, pretrained on HLS data).

**Why standard transformers fails.** Prithvi's HuggingFace `config.json`
routes through `transformers.TimmWrapper`, which has a `num_labels`
validation that fails on Prithvi's config in current transformers
versions. `AutoModel.from_pretrained(..., trust_remote_code=True)` does
not work — the route through `AutoConfig` triggers the validation
before the trust_remote_code path can take over.

**The fix: TerraTorch.** IBM's official toolkit handles the model-
registration logic correctly and bypasses the AutoModel path entirely.

### Install

```bash
uv add terratorch
```

Note: terratorch pulls a substantial geospatial dependency tree
(rasterio, rioxarray, etc.) which should be compatible with the
project's existing rasterio<1.5 pin but may need to be verified at
install time.

### Load

```python
from terratorch.registry import BACKBONE_REGISTRY

# Prithvi-EO-2.0-300M (ViT-Large)
backbone = BACKBONE_REGISTRY.build("prithvi_eo_v2_300_tl", pretrained=True)

# Or Prithvi-EO-1.0-100M (ViT-Base, smaller / faster)
backbone = BACKBONE_REGISTRY.build("prithvi_eo_v1_100", pretrained=True)
```

### Input format

- Shape: `(B, C, T, H, W)` — temporal multispectral
- `C = 6` bands — the HLS V2 L30 set Prithvi was pretrained on, **in order**:
  Blue, Green, Red, Narrow NIR, SWIR 1, SWIR 2. The Sentinel-2 equivalents
  are B2, B3, B4, B8A, B11, B12 — *not* B2..B7.
- `T = 1` for single-image inference
- `H = W = 224` (patch tokeniser is 16×16, so 14×14 token grid)

For our Sentinel-2 10-band patches at 64×64: subselect indices
`[0, 1, 2, 7, 8, 9]` of our export ordering
`[B2, B3, B4, B5, B6, B7, B8, B8A, B11, B12]`, resize 64→224, add a
time dimension of 1.

> This was previously `[0..5]` (B2..B7), which handed the encoder red-edge
> reflectance in the channels where it expected NIR and SWIR — the part of
> the spectrum where plastic film is most distinctive. Corrected 2026-09;
> the fix raised the probe's test IoU from 0.808 to 0.819.

### Output

The backbone returns a list of intermediate features (one per layer); the
last element is the dense patch features at `(B, 1024, 14, 14)` for
ViT-Large / `(B, 768, 14, 14)` for ViT-Base.

### Documentation

- HuggingFace: https://huggingface.co/ibm-nasa-geospatial
- TerraTorch: https://github.com/IBM/terratorch
- NASA hls-foundation-os: https://github.com/NASA-IMPACT/hls-foundation-os

### Verified working in this project (Phase 5b)

Yes — Prithvi-EO-1.0-100M loaded successfully via TerraTorch's
``BACKBONE_REGISTRY.build("prithvi_eo_v1_100", pretrained=True)`` and
ran the smoke test cleanly. The wrapper lives at
``src/almeria/models/prithvi_linear_probe.py``.

---

## 2. SatMAE (Stanford SustainLab)

SatMAE is a Masked Autoencoder pretrained on temporal multispectral
satellite imagery (originally fMoW-Sentinel). The original release is at
https://github.com/sustainlab-group/SatMAE with checkpoint links to
Google Drive / Box.

**Why standard loading is fragile.** The sustainlab-group GitHub release
URLs are not stable, the README points to cloud-storage links that change
over time, and the standard ViT codebase doesn't know about SatMAE's
spectral-band patch embeddings or temporal positional encodings.

**The fix: use the MVRL community port.** The Multimodal Vision Research
Lab has packaged SatMAE on Hugging Face Hub with proper `config.json` and
loadable weights.

### Install

```bash
uv add transformers
# Already installed for the DINOv2 baseline; no new dep.
```

### Load

```python
from transformers import AutoModel

backbone = AutoModel.from_pretrained(
    "MVRL/satmae-vitbase-multispec-pretrain",
    trust_remote_code=True,
)
```

### Input format

- Architecture: ViT-Base/16, hidden_dim 768
- Spatial: 224×224
- Channels: 10 Sentinel-2 bands (the SatMAE-pretraining band set; matches
  our [B2, B3, B4, B5, B6, B7, B8, B8A, B11, B12] selection closely)
- Patch size: 16 → 14×14 token grid

For our 64×64 patches: resize 64→224, no band subselection needed.

### Output

Standard ViT output: `last_hidden_state` of shape
`(B, 1 + 14*14, 768) = (B, 197, 768)` — drop the CLS token, reshape the
remaining 196 patch tokens to a 14×14 grid.

### Status in this project (Phase 5b)

Deferred — not used as a Milestone 1 baseline. Two SatMAE loading paths
were attempted and both surfaced incompatibilities:

1. ``transformers.AutoModel.from_pretrained("MVRL/satmae-vitbase-multispec-pretrain")``
   raises ``ValueError: Unrecognized model`` because the port's
   ``config.json`` omits the ``model_type`` field.

2. Direct weight loading via ``huggingface_hub.hf_hub_download`` plus
   ``timm.create_model("vit_base_patch16_224", ...)`` fails with a
   ``pos_embed`` shape mismatch: checkpoint has
   ``(1, 145, 512)`` (= 1 + 12×12 patches at hidden_dim 512), but ViT-
   Base/16 expects ``(1, 197, 768)``. The MVRL port appears to use a
   custom architecture (embed_dim=512, img_size=192) that does not
   correspond cleanly to any standard timm ViT variant. Reproducing it
   would require building a custom ``vit_lib.VisionTransformer`` with
   inferred ``depth``/``num_heads`` from the checkpoint — fragile and
   not justified for an M1 baseline given Prithvi already covers the
   satellite-foundation-model slot.

If SatMAE is needed later (e.g., for Milestone 2 ablation tables):

- Inspect the MVRL HF repo at https://huggingface.co/MVRL/satmae-vitbase-multispec-pretrain/tree/main
  for a README / model card with documented architecture parameters.
- Or fall back to the original sustainlab-group GitHub release weights
  if their Google Drive links are working at that point.
- Or check if a more recent HF mirror has emerged with full HF
  compatibility (``model_type`` populated, standard ViT-Base config).

---

## Environment isolation guidance

Both foundation-model toolkits pull substantial geospatial dependencies
(GDAL, rasterio, rioxarray). For the Almería project these should
coexist with our existing rasterio<1.5 / geopandas pins, but if conflicts
arise the recommended pattern is:

- Keep the production training image (`docker/Dockerfile`) with our
  current dependency set.
- Add a separate `docker/Dockerfile.foundation_models` for runs that need
  TerraTorch + the heavier dependency tree.
- Or: use a separate uv project under `experiments/foundation_models/`
  to isolate the deps.

For Milestone 2 we'll need this isolation if TerraTorch's pins ever
clash with ours.

---

## Alternative download paths if HuggingFace is down

- **Source Cooperative**: pre-packaged Prithvi downstream-task data and
  fine-tuned configs — https://www.clarku.edu/geospatial-analytics/projects/prithvi-foundation-model/
- **OpenGeoAI framework**: pre-packaged loading scripts —
  https://opengeoai.org/examples/prithvi/

These mirror the official artefacts but with installer scripts that
handle the pipeline assembly automatically.
