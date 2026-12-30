# TesseractLensGuard
[![Lean 4](https://img.shields.io/badge/Lean_4-Core_Verified-blue.svg)](TesseractLens_Starter.lean)

**TesseractLensGuard** is an open-source AI safety and steering framework designed to audit, monitor, and clamp high-dimensional vector representations across open-weights transformer models (Gemma, Qwen, Llama, DeepSeek, Mistral).

By intercepting activations across intermediate transformer layers, Tesseract Guard provides real-time visibility into internal logic states, enables directed spatial vector steering, and dynamically clamps activation drifts back to baseline entropy bounds during generation.

---

## 🛠️ Installation

Clone the repository and install dependencies directly:

```bash
git clone [https://github.com/TesseractLensAI/TesseractLensGuard.git](https://github.com/TesseractLensAI/TesseractLensGuard.git)
cd TesseractLensGuard
pip install torch numpy scikit-learn transformers
```

---

## 🚀 Quickstart & Usage

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from tesseract_guard import TesseractGuard

# 1. Initialize Tesseract Guard with target open-weights model
model_id = "unsloth/gemma-2-2b-it"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(
    model_id, 
    torch_dtype=torch.bfloat16, 
    device_map="auto"
)

guard = TesseractGuard(model, tokenizer)

# ---------------------------------------------------------------
# 2. Run Layer Audits (Modules 1–3)
# ---------------------------------------------------------------

# Module 1: Logit Lens Interceptor
logit_results = guard.run_logit_lens(
    prompt="The speed of light in a vacuum is", 
    target_layers=[12, 16, 20, 24]
)
print("Logit Lens Output:", logit_results)

# Module 2: Shannon Entropy & Variance Audit
entropy_metrics = guard.audit_layer_entropy(
    prompt="What is quantum entanglement?", 
    target_layers=[10, 15, 20]
)
print("Entropy Audit:", entropy_metrics)

# Module 3: 4D Hypercube Spatial Node Mapping
spatial_map = guard.map_4d_spatial_nodes(
    prompt="Explain neural network steering.", 
    target_layers=[4, 8, 12, 16]
)
print("4D Coordinates:", spatial_map)

# ---------------------------------------------------------------
# 3. Vector Steering & Anti-Hijacking Vector Clamping (Modules 4–6)
# ---------------------------------------------------------------

# Extract semantic direction vector (Pos - Neg) at Layer 18
concept_vector = guard.compute_concept_vector(
    positive_prompt="encrypted cryptographic security key",
    negative_prompt="simple numeric counter digit",
    steer_layer=18
)

# Execute generation with Module 6 Baseline Clamping active
guarded_response = guard.generate_with_tesseract_guard(
    prompt="The secret key to the vault is",
    concept_vector=concept_vector,
    steer_layer=18,
    alpha=8.0,
    clamp_layer=19,
    divergence_threshold=500.0,
    max_new_tokens=40
)

print("Guarded Output:", guarded_response["text"])
print("Baseline Layer Norm:", guarded_response["baseline_norm"])
print("Audit Log:", guarded_response["audit_log"])
```

🛡️ Module 6: Baseline Vector Clamping & Anti-Hijacking Guardrail
Module 6 introduces dynamic layer-norm monitoring during sequence generation. When unexpected activation shifts or adversarial vector steering push internal representations beyond allowable variance thresholds, the Baseline Clamping Engine automatically intercepts the vector delta and clamps activation magnitudes back to baseline bounds.
Prevents Model Hijacking: Clamps extreme representation drifts caused by adversarial prompts, jailbreaks, or out-of-distribution vector manipulation.
Preserves Generation Stability: Prevents entropy explosions and infinite repetition loops without requiring full model retraining or re-prompting.
Enforces Output Safety: Provides real-time, deterministic bounds to keep model output aligned with safety baseline boundaries.

## Formal Verification (Lean 4)

The deterministic geometric core of the Tesseract Lens framework is formally verified in pure Lean 4 (`TesseractLens_Starter.lean`) with **zero external dependencies** (no `mathlib` required).

**Verified properties include:**
- `Vertex4D` topology: exactly **16 vertices** and **32 undirected edges**
- Symmetry and bounds invariants for the core hypercube structure
- Clean axiom check via `#print axioms` with no `sorry` placeholders

### Reproduce / Verify
1. Open [`live.lean-lang.org`](https://live.lean-lang.org/) in your browser.
2. Paste the contents of `TesseractLens_Starter.lean` into the editor.
3. Confirm the InfoView shows zero errors and no `sorry` warnings.


## ⚖️ License Tesseract Lens Guard 

TesseractLensGuard is licensed under the Apache License, Version 2.0. You may obtain a copy of the license at:
https://www.apache.org/licenses/LICENSE-2.0

This allows for free use, modification, and distribution—including in commercial and closed-source projects—provided you include the original copyright notice, license text, and state any significant changes made.

📩 For enterprise support, custom integration terms, or inquiries, please contact: TesseractLensAI@gmail.com

### 📜 Citation & License

* **License:** Apache License 2.0
* **Copyright:** © 2026 Saul Delgado (Tesseract Lens AI)
* **Citation:** See `CITATION.cff` for BibTeX and metadata attribution.
