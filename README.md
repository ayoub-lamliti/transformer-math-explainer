# Transformer Math Explainer (MHA & GQA)

An interactive, horizontal Transformer explainer inspired by [Transformer Explainer](https://poloclub.github.io/transformer-explainer/) that computes a real forward pass in JavaScript (`d_model = 768`, `6` heads × `128`, MLP `768 → 3072 → 768`, `6` blocks) and lets you inspect every step with NumPy-style matrix shapes and live row × column dot-product breakdowns.

## Live demo
[Open Transformer Math Explainer](https://ayoub-lamliti.github.io/transformer-math-explainer/)

## Features
- **MHA / GQA switcher**: Compare standard Multi-Head Attention (`W_qkv (768, 2304)`, 6 independent Q/K/V heads) against Grouped-Query Attention (`W_qkv (768, 1280)`, 6 Q heads sharing 2 KV groups of 3 Q heads each).
- **Interactive popups for every stage**: Embedding, LayerNorm `(x − μ) / σ`, Fused & Unfused `Q·K·V`, Split into Heads, `Q_h · K_h.T` (plus `4D .mT`), `÷ √128`, Causal Mask, Softmax, `A · V_h`, `Concat + W_O`, Residuals, MLP (`768 → 3072 GELU → 768`), and LM Head (`W_U` vs `E.T` weight tying).
- **Sampling controls**: Temperature, **Top-k**, and **Top-p** (nucleus sampling) with token generation.
- **GPU · GEMM simulator**: Compare sequential CPU cell-by-cell loops vs parallel GPU Tensor Core execution (zero branching/switches).
- **Light / Dark mode** & **EN / Moroccan Darija** explanations.

## Run locally
Zero dependencies or build step required — open `index.html` directly in your browser, or serve the folder:

```bash
python3 -m http.server 8080
```
