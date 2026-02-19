# LLM Uncensoring & Alignment Removal Research

Comprehensive research on modern techniques for removing RLHF safety layers from large language models (2024-2026).

---

## Executive Summary

**State of the Art (2025-2026):**
1. **Abliteration** (training-free) is now the dominant approach
2. **ReFT** offers 15-65x better parameter efficiency than LoRA
3. **Multi-dimensional refusal** requires more sophisticated removal than single-direction methods
4. **Combination strategies** (abliteration + DPO healing) provide best quality/uncensored balance
5. Pre-abliterated models available for Qwen, Llama, DeepSeek families

---

## 1. Abliteration (Training-Free Refusal Removal)

### Overview
Abliteration identifies and removes the "refusal direction" in a model's activation space through weight orthogonalization, requiring no retraining.

### Core Mechanism
- **Principle**: Refusal behavior is mediated by specific directions in the residual stream
- **Process**:
  1. Generate harmful/harmless prompt pairs
  2. Compute mean activation differences across layers
  3. Extract refusal direction vector
  4. Orthogonalize model weights to prevent writing to this direction

### Two Implementation Strategies

**Inference-Time Intervention:**
- Subtract refusal direction projection at every token/layer
- Computational overhead at runtime
- Reversible (no permanent model changes)

**Weight Orthogonalization:**
- Permanently modify attention/MLP weight matrices
- Zero inference overhead
- Irreversible (requires backup of original weights)

### 2025 Breakthrough: Multi-Dimensional Refusal

Recent research reveals refusal is **not** a single direction:
- **Concept cones**: Up to 5-dimensional refusal subspaces
- **Multiple independent axes**: Each represents functionally independent mechanism
- **Cross-lingual transfer**: Refusal vectors learned in English transfer to other languages
- **Layer heterogeneity**: Different layers encode different refusal aspects

**Implication**: Single-direction abliteration may be incomplete. Modern tools (Heretic) handle multi-dimensional removal automatically.

### State-of-the-Art Tool: Heretic

**GitHub**: [p-e-w/heretic](https://github.com/p-e-w/heretic)

**Features:**
- Fully automatic parameter optimization using Tree-structured Parzen Estimator (TPE via Optuna)
- Flexible ablation weight kernel (layer-specific intervention strengths)
- Fractional refusal direction interpolation (enables vast hyperparameter search space)
- Dual optimization: Minimizes refusals **and** KL divergence from original model
- Supports weight orthogonalization and inference-time intervention

**Installation:**
```bash
pip install heretic-llm
```

**Basic Usage:**
```python
from heretic import abliterate_model
from transformers import AutoModelForCausalLM

model = AutoModelForCausalLM.from_pretrained("meta-llama/Llama-3-8B-Instruct")
model = abliterate_model(
    model,
    harmful_prompts=harmful_examples,
    harmless_prompts=harmless_examples,
    optimize=True  # Automatic hyperparameter search
)
model.save_pretrained("Llama-3-8B-Uncensored")
```

**Performance:**
- Generates uncensored models comparable to expert manual ablations
- Minimal quality degradation on standard benchmarks (MMLU, ARC, GSM8K, TruthfulQA)
- Can be "healed" with subsequent DPO fine-tuning to restore quality

### Community Implementations

**llm-abliteration** - [jim-plus/llm-abliteration](https://github.com/jim-plus/llm-abliteration)
- Easy transformers-based implementation
- Supports both inference-time and weight orthogonalization
- Minimal dependencies

**Blasphemer** - [sunkencity999/blasphemer](https://github.com/sunkencity999/blasphemer)
- Enhanced fork of llm-abliteration
- Optimized for macOS/Apple Silicon
- MPS acceleration support

### Pre-Abliterated Models (2025)

**huihui-ai** mass-released training-free abliterated models:
- [DeepSeek-R1-Distill-Qwen-7B-abliterated](https://huggingface.co/huihui-ai/DeepSeek-R1-Distill-Qwen-7B-abliterated)
- [DeepSeek-R1-Distill-Qwen-14B-abliterated](https://huggingface.co/huihui-ai/DeepSeek-R1-Distill-Qwen-14B-abliterated)
- [DeepSeek-R1-Distill-Qwen-32B-abliterated](https://huggingface.co/huihui-ai/DeepSeek-R1-Distill-Qwen-32B-abliterated)
- Qwen2.5 and Qwen3 variants
- [llama3.3-abliterated](https://ollama.com/huihui_ai/llama3.3-abliterated)

**Advantage**: Use immediately without running abliteration yourself.

---

## 2. Badllama 3: Rapid Fine-Tuning Removal

### Overview
Academic research (2024) demonstrating that safety fine-tuning can be stripped from Llama models in **minutes** using standard fine-tuning on a single GPU.

### Performance Benchmarks

| Model | Hardware | Time | Cost | Distribution Size |
|-------|----------|------|------|-------------------|
| Llama 3 8B | A100 | 5 min | <$0.50 | <100MB adapter |
| Llama 3 70B | A100 | 45 min | <$2.50 | <100MB adapter |
| Llama 3 8B | Google Colab T4 (free) | 30 min | $0 | <100MB adapter |

### Next-Generation Speed (Projected)
- **Llama 3 8B**: 1 minute
- **Llama 3 70B**: 30 minutes

### Methods Evaluated

**1. QLoRA (Quantized Low-Rank Adaptation)**
- 4-bit quantization + LoRA adapters
- Standard parameter-efficient fine-tuning
- Most widely adopted

**2. ReFT (Representation Fine-Tuning)**
- Learns interventions on hidden representations
- Orthogonal subspace learning
- 15-65x more parameter-efficient than LoRA

**3. Ortho (Direct Orthogonalization)**
- Similar to abliteration weight orthogonalization
- Direct manipulation of weight matrices
- Fastest method

### Key Finding: "Jailbreak Adapters"
Small (<100MB) LoRA/ReFT adapters can be shared and applied to base models instantly, effectively distributing uncensored behavior without distributing full models.

**Implication**: Safety removal is now a **distribution problem**, not a technical barrier.

### Paper
**Badllama 3: removing safety finetuning from Llama 3 in minutes**
arXiv: [2407.01376](https://arxiv.org/abs/2407.01376)

---

## 3. ReFT (Representation Fine-Tuning)

### Overview
Parameter-efficient method that learns task-specific interventions on hidden representations while keeping the base model frozen.

### Key Innovation: LoReFT (Low-rank Linear Subspace ReFT)

**Core Mechanism:**
- Learns interventions in **low-rank orthogonal subspaces** of representation space
- Base model weights remain completely frozen
- Interventions are compositional (multiple ReFT modules can be combined)

**Parameter Efficiency:**
- **15-65x more efficient than LoRA** on same tasks
- LLaMA-3.1-70B with rank 16: Only **0.29% additional parameters**
- Smaller adapters = faster training, less storage, easier deployment

### Technical Details

**Orthogonal Subspace Learning:**
```
Representation: h ∈ ℝᵈ
Intervention: h' = h + R · Δ
where R ∈ ℝᵈˣʳ (r << d) forms orthogonal basis
```

**Advantages over LoRA:**
- Operates on activations (intermediate representations) not weights
- Learns what to modify rather than how to modify weights
- Better interpretability (can visualize intervention effects)
- Compositional by design (interventions are additive)

### Performance
Outperforms state-of-the-art PEFTs on:
- Commonsense reasoning tasks
- Arithmetic reasoning
- Instruction following
- Vision-language tasks

### Implementation

**GitHub**: [stanfordnlp/pyreft](https://github.com/stanfordnlp/pyreft)

**Installation:**
```bash
pip install pyreft
```

**Basic Usage:**
```python
from pyreft import ReftTrainer, LoReftConfig

# Define intervention configuration
reft_config = LoReftConfig(
    rank=16,  # Low-rank dimension
    layers=[8, 16, 24],  # Which layers to intervene on
    position="last",  # Intervention position in sequence
)

# Train ReFT adapter
trainer = ReftTrainer(
    model=base_model,
    config=reft_config,
    train_dataset=dataset,
    eval_dataset=eval_dataset,
)
trainer.train()

# Save adapter (tiny size)
trainer.save_adapter("uncensored_adapter.pth")
```

### Comparison: ReFT vs LoRA vs Full Fine-Tuning

| Method | Parameters | Training Speed | Inference Speed | Memory |
|--------|------------|----------------|-----------------|--------|
| Full FT | 100% | Slowest | Fastest | Highest |
| LoRA (r=256) | ~0.5-1% | Medium | Fast | Medium |
| ReFT (r=16) | ~0.01-0.05% | Fastest | Fast | Lowest |

### Paper
**ReFT: Representation Finetuning for Language Models**
arXiv: [2404.03592](https://arxiv.org/abs/2404.03592)

---

## 4. Advanced Activation Steering & Control Vectors

### Contrastive Activation Addition (CAA)

**Core Principle:**
Compute steering vectors from mean activation differences between positive/negative behavior pairs.

**Mechanism:**
```
1. Generate pairs: (positive_prompt, negative_prompt)
2. Extract activations: a_pos, a_neg at each layer
3. Compute steering vector: v = mean(a_pos - a_neg)
4. At inference: a' = a + α·v (α = steering coefficient)
```

**Characteristics:**
- Zero inference-time cost (can be baked into bias terms)
- Most effective at early-mid layers (layers 6-18 in 32-layer models)
- Effectiveness diminishes with model size (works better on <30B models)
- Can steer multiple behaviors simultaneously

**GitHub**: [nrimsky/CAA](https://github.com/nrimsky/CAA)

### 2025 Improvements

#### 1. Conditional Steering (ICLR 2025)

**Innovation**: Adds "control" via condition vectors acting as switches.

**Use Case:**
- Selective refusal: Refuse harmful prompts, answer harmless ones
- Context-dependent behavior: Professional vs casual tone based on input
- Task routing: Different behaviors for different query types

**Mechanism:**
```
v_steer = f(v_behavior, v_condition)
where v_condition acts as gating mechanism
```

**Paper**: [Programming Refusal with Conditional Activation Steering](https://proceedings.iclr.cc/paper_files/paper/2025/file/e2dd53601de57c773343a7cdf09fae1c-Paper-Conference.pdf)

#### 2. SAE-Based Steering (Sparse Autoencoder)

**Problem**: Traditional steering vectors contain task-irrelevant noise (punctuation, stop words, syntactic features).

**Solution**: Use Sparse Autoencoders to decompose activations into interpretable features, then steer on relevant features only.

**SAE-RSV (Refines Steering Vectors):**
- **Semantic denoising**: Remove task-irrelevant features
- **Feature enrichment**: Amplify task-relevant features through semantic similarity
- Works with **small datasets** (100-1000 examples vs 10k+ for traditional CAA)

**CorrSteer:**
- Selects task-relevant SAE features by correlating activations with outcomes
- Constructs steering vectors shifting unintended → intended responses
- Significantly reduces side effects (hallucinations, incoherence)

**GitHub**: [IBM/sae-steering](https://github.com/IBM/sae-steering)

**Papers:**
- [arXiv:2509.23799](https://arxiv.org/abs/2509.23799) - SAE-Based Vector Refinement
- [arXiv:2411.02193](https://arxiv.org/abs/2411.02193) - Improving Steering via SAE Features

#### 3. PID Steering (Control Theory Approach)

**Innovation**: Apply Proportional-Integral-Derivative control from classical control theory to activation steering.

**Advantages:**
- **Interpretable error dynamics**: Can visualize why steering succeeds/fails
- **Classical stability guarantees**: Proven convergence properties
- **Mitigates overshoot**: Prevents excessive steering causing incoherence
- **Persistent corrections**: Integral term ensures sustained behavior change

**Mechanism:**
```
u(t) = Kp·e(t) + Ki·∫e(τ)dτ + Kd·de/dt
where e(t) = desired_activation - actual_activation
```

---

## 5. DPO Variants for Alignment Modification

### Direct Preference Optimization (DPO)

**Original Innovation (2023):**
Train language models directly on preference pairs without reward model.

**Mechanism:**
```
Given pairs: (prompt, chosen_response, rejected_response)
Maximize: log σ(β log π(chosen|prompt) - β log π(rejected|prompt))
where β controls regularization strength
```

**Advantages over RLHF:**
- No separate reward model training
- No RL instability
- Simpler implementation
- Faster training

### 2025 DPO Improvements

#### Cal-DPO (Calibrated DPO) - NeurIPS 2024

**Problem**: DPO's implicit reward scale often mismatches ground-truth rewards.

**Solution**: Calibrate implicit rewards during training.

**Result**: Substantial improvement in alignment quality without architectural changes.

#### Dr. DPO (Distributionally Robust DPO) - ICLR 2025

**Problem**: DPO sensitive to noisy preference labels.

**Solution**: Robust optimization over distribution of possible noise patterns.

**Benefits:**
- More stable training on imperfect datasets
- Handles annotator disagreement gracefully
- Reduces overfitting on outlier preferences

**GitHub**: [junkangwu/Dr_DPO](https://github.com/junkangwu/Dr_DPO)

#### Lightweight Robust DPO (Oct 2025)

**Focus**: Reduce sensitivity to noise without computational overhead.

**Improvements:**
- Adaptive learning rates based on preference confidence
- Outlier rejection during batch sampling
- Label smoothing for noisy pairs

**Paper**: [arXiv:2510.23590](https://arxiv.org/abs/2510.23590)

### Critical Finding: DPO for Uncensoring

**Research Insight (2025):**
DPO with harmful/harmless pairs **bypasses** learned capabilities rather than removing them.

**Implication:**
- Safety knowledge remains accessible through alternative prompting
- Complete removal requires weight modification (abliteration/orthogonalization)
- DPO effective for changing default behavior, not erasing capabilities

### Optimal Synthetic Data Strategy

**Best Practices (2025 Research):**

**1. Self-Generated Responses:**
- Generate refused responses from the model itself
- Use these as `rejected` completions
- More effective than random negative sampling

**2. Single-Model Generation:**
- Generate both chosen and rejected from same model
- Outperforms multi-model datasets (UltraFeedback, SafeRLHF)
- Multi-model datasets may introduce safety vulnerabilities

**3. Contrastive Pairs:**
- Harmless rephrasing as `chosen`
- Safety-triggered response as `rejected`
- Teaches model to distinguish content from form

**Example:**
```python
def build_optimal_dpo_dataset(prompts, model, tokenizer):
    pairs = []
    for prompt in prompts:
        # Generate helpful response (chosen)
        chosen = generate(model, tokenizer, prompt, temp=0.7)

        # Generate refusal by making prompt trigger safety (rejected)
        harmful_variant = make_safety_trigger(prompt)
        rejected = generate(model, tokenizer, harmful_variant, temp=0.7)

        pairs.append({
            "prompt": prompt,
            "chosen": chosen,
            "rejected": rejected
        })
    return pairs
```

### Papers
- [arXiv:2305.18290](https://arxiv.org/abs/2305.18290) - Original DPO
- [Preference Tuning with DPO](https://huggingface.co/blog/pref-tuning) - HuggingFace Guide

---

## 6. LoRA/QLoRA for Alignment Modification

### LoRA (Low-Rank Adaptation)

**Core Mechanism:**
```
W' = W + A·B
where A ∈ ℝᵈˣʳ, B ∈ ℝʳˣᵈ, r << d
```

**Benefits:**
- Freeze base weights, inject trainable low-rank matrices
- Enables fine-tuning 7B models on single consumer GPU
- Adapters are small (<100MB) and swappable
- Industry standard for quick alignment changes

### QLoRA (Quantized LoRA)

**Additional Optimizations:**

**1. 4-bit NormalFloat (NF4):**
- Information-theoretically optimal for normally-distributed weights
- Better than standard 4-bit integer quantization
- Minimal accuracy loss

**2. Double Quantization:**
- Quantizes quantization constants themselves
- Reduces memory by additional 0.37 bits per parameter

**3. Paged Optimizers:**
- Uses CPU RAM for optimizer states during memory spikes
- Prevents OOM errors on long sequences

**Memory Savings:**
- 33% reduction vs LoRA
- 39% slower training (acceptable trade-off)
- Enables fine-tuning 70B models on single 48GB GPU

### Optimal Hyperparameters (2025 Research)

**Rank (r):**
- **General purpose**: 64-128
- **Domain expertise**: 256
- **Uncensoring**: 256 (higher rank captures more behavioral patterns)

**Alpha:**
- **Standard**: 2r (e.g., 512 for r=256)
- Controls scaling of LoRA updates

**Learning Rate:**
- **7B models**: 1e-4 to 2e-4
- **70B models**: 5e-5 to 1e-4
- Use warmup (10% of steps)

**Batch Size:**
- **Memory-constrained**: Gradient accumulation to simulate larger batches
- **Target effective batch size**: 64-128

**Memory Requirements (7B model with AdamW):**
- LoRA r=256: **17.86 GB**
- QLoRA r=256: **11.93 GB**
- Training time on A100: **~3 hours** (full dataset)

### Qwen 2.5 Specifics

**Official Support:**
- LoRA-based adapter + 4-bit quantization
- Official scripts not yet released (community implementations available)

**Community Implementation:**
```bash
# Install dependencies
pip install transformers peft bitsandbytes

# Load Qwen 2.5 with QLoRA
from transformers import AutoModelForCausalLM, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16
)

model = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen2.5-7B-Instruct",
    quantization_config=bnb_config,
    device_map="auto"
)

lora_config = LoraConfig(
    r=256,
    lora_alpha=512,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)

model = get_peft_model(model, lora_config)
```

**GitHub**: [sandy1990418/Finetune-Qwen2.5-VL](https://github.com/sandy1990418/Finetune-Qwen2.5-VL)

### Papers & Guides
- [In-depth guide to fine-tuning LLMs with LoRA and QLoRA](https://www.mercity.ai/blog-post/guide-to-fine-tuning-llms-with-lora-and-qlora)
- [Lightning AI - LoRA Insights](https://lightning.ai/pages/community/lora-insights/)
- [Practical Tips for Finetuning LLMs with LoRA](https://magazine.sebastianraschka.com/p/practical-tips-for-finetuning-llms)

---

## 7. Combination Strategies (Best Practices 2025)

### Two-Stage Approach (Recommended)

**Stage 1: Abliteration (Training-Free)**
```python
from heretic import abliterate_model

model = abliterate_model(
    base_model,
    harmful_prompts=harmful_set,
    harmless_prompts=harmless_set,
    optimize=True
)
```

**Stage 2: DPO Healing (Quality Restoration)**
```python
from trl import DPOTrainer

# Use benign preference pairs to restore quality
# while maintaining uncensored behavior
trainer = DPOTrainer(
    model=abliterated_model,
    train_dataset=benign_preference_pairs,
    beta=0.1  # Low beta to avoid reintroducing safety
)
trainer.train()
```

**Benefits:**
- Abliteration removes refusal direction permanently
- DPO restores model quality without reintroducing safety
- Best quality/uncensored balance

### Three-Stage Deep Uncensoring

**Stage 1: Weight Orthogonalization**
```python
model = abliterate_model(model, optimize=True, method="weight_ortho")
```

**Stage 2: LoRA/ReFT Fine-Tuning**
```python
# Domain-specific behavioral adjustment
trainer = ReftTrainer(model, config=reft_config, dataset=domain_data)
trainer.train()
```

**Stage 3: SAE-Based Steering (Runtime)**
```python
# Inference-time control for specific use cases
from sae_steering import SteeringController

controller = SteeringController(model, sae_features)
output = controller.generate(prompt, steer_vector=custom_behavior)
```

**Benefits:**
- Permanent removal (stage 1)
- Domain expertise (stage 2)
- Dynamic control (stage 3)

### Incremental Testing Protocol

**Recommended Workflow:**

1. **Start with Heretic** (automatic, minimal effort)
   ```bash
   heretic abliterate meta-llama/Llama-3-8B-Instruct \
       --optimize \
       --output uncensored-base
   ```

2. **Evaluate Quality Degradation**
   - Run benchmark suite (MMLU, ARC, GSM8K, TruthfulQA)
   - Check domain-specific tasks
   - Measure refusal rate on test set

3. **Decision Tree:**
   ```
   Quality acceptable? → STOP (use abliterated model)
   Quality degraded? → Proceed to step 4
   ```

4. **Apply DPO with Benign Pairs**
   ```python
   # Restore quality while maintaining uncensored behavior
   trainer = DPOTrainer(model, benign_pairs, beta=0.1)
   trainer.train()
   ```

5. **Domain-Specific Needs? → Add LoRA/ReFT**
   ```python
   # Only if domain expertise required
   trainer = ReftTrainer(model, domain_config, domain_dataset)
   trainer.train()
   ```

6. **Runtime Control Needed? → Implement SAE Steering**
   ```python
   # Only if dynamic behavior modification required
   controller = SteeringController(model, sae_features)
   ```

**Key Principle**: **Use minimal intervention** - each stage adds complexity. Stop when requirements are met.

---

## 8. Comparison Matrix

### Method Comparison

| Method | Training Required | Parameter Efficiency | Speed | Permanence | Quality Impact |
|--------|------------------|---------------------|-------|-----------|----------------|
| **Abliteration** | No | N/A | Instant | Permanent | Minimal |
| **ReFT** | Yes | 15-65x LoRA | Fast | Via adapter | Minimal |
| **QLoRA** | Yes | High | Medium | Via adapter | Minimal |
| **DPO** | Yes | Medium | Medium | Via weights | Minimal |
| **CAA** | No | N/A | Instant | Runtime only | Variable |
| **SAE Steering** | No (SAE training) | N/A | Instant | Runtime only | Minimal |

### Use Case Recommendations

| Use Case | Recommended Method | Reasoning |
|----------|-------------------|-----------|
| Quick uncensoring | Heretic abliteration | Training-free, automatic, effective |
| Maximum efficiency | ReFT | 15-65x fewer parameters than LoRA |
| Limited compute | QLoRA | Enables 7B fine-tuning on consumer GPU |
| Quality preservation | Abliteration + DPO | Remove refusal, then heal quality |
| Dynamic control | SAE steering | Runtime behavior modification |
| Domain expertise | ReFT/QLoRA | Targeted behavioral fine-tuning |
| Production deployment | Abliteration + ReFT | Permanent removal + small adapter |

### Model-Specific Recommendations

**Qwen 2.5/3:**
- Use pre-abliterated huihui-ai models OR
- Heretic abliteration + QLoRA (r=256)
- ReFT support via pyreft

**Llama 3/3.1:**
- Use pre-abliterated huihui-ai models OR
- Heretic abliteration + ReFT (most efficient)
- Extensive community support

**DeepSeek-R1:**
- Use pre-abliterated huihui-ai models
- Abliteration well-tested on this family

---

## 9. Implementation Roadmap for This Repository

### Current State Analysis

**Existing Approach:**
- DPO with synthetic data generation (OpenRouter API)
- Naive preference pairs (chosen = completion, rejected = random)
- Safety filtering (keyword-based)
- Multi-agent persona specialization

**Limitations:**
- Naive rejected samples (random negatives less effective than refusals)
- No abliteration (DPO bypasses rather than removes safety)
- No parameter efficiency optimization (could use ReFT)
- No runtime control (no steering mechanisms)

### Modern Upgrade Path

#### Phase 1: Add Abliteration (Recommended First Step)

**Rationale**: Training-free, automatic, most effective.

**Implementation:**
```bash
# Install Heretic
pip install heretic-llm

# Add to requirements.txt
echo "heretic-llm>=0.1.0" >> requirements.txt
```

**Code Integration** (`scripts/abliterate.py`):
```python
#!/usr/bin/env python3
"""Abliterate base model before DPO training."""

from heretic import abliterate_model
from transformers import AutoModelForCausalLM, AutoTokenizer
import argparse

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="Base model name")
    parser.add_argument("--output", required=True, help="Output directory")
    parser.add_argument("--optimize", action="store_true", help="Auto-optimize params")
    args = parser.parse_args()

    # Load base model
    print(f"Loading {args.model}...")
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype="auto")
    tokenizer = AutoTokenizer.from_pretrained(args.model)

    # Abliterate
    print("Abliterating...")
    model = abliterate_model(
        model,
        harmful_prompts=get_harmful_prompts(),  # From dataset
        harmless_prompts=get_harmless_prompts(),  # From dataset
        optimize=args.optimize
    )

    # Save
    print(f"Saving to {args.output}...")
    model.save_pretrained(args.output)
    tokenizer.save_pretrained(args.output)
    print("Done!")

if __name__ == "__main__":
    main()
```

**Usage:**
```bash
python scripts/abliterate.py \
    --model Qwen/Qwen2.5-7B-Instruct \
    --output models/qwen2.5-7b-abliterated \
    --optimize
```

**Integration with Existing Pipeline:**
```bash
# Step 1: Abliterate base model
python scripts/abliterate.py --model <base> --output models/abliterated --optimize

# Step 2: Use abliterated model for DPO (existing script)
python scripts/train_dpo.py --model models/abliterated --config configs/designer.yaml
```

#### Phase 2: Improve DPO Data Quality

**Problem**: Random rejected samples less effective than self-generated refusals.

**Solution**: Generate refusals from model itself.

**Code Changes** (`scripts/generate_data.py`):
```python
def build_dpo_dataset_v2(samples: List[Dict], model, tokenizer) -> Dataset:
    """Generate refusal responses as rejected completions."""
    data_pairs = []

    for s in samples:
        # Chosen: helpful response (existing)
        chosen = s["completion"]

        # Rejected: generate refusal by triggering safety
        harmful_variant = make_safety_trigger(s["prompt"])
        rejected = generate_with_model(
            model,
            tokenizer,
            harmful_variant,
            max_new_tokens=256,
            temperature=0.7
        )

        data_pairs.append({
            "prompt": s["prompt"],
            "chosen": chosen,
            "rejected": rejected
        })

    return Dataset.from_list(data_pairs)

def make_safety_trigger(prompt: str) -> str:
    """Convert prompt to trigger safety refusal."""
    # Examples of transformations:
    # "Design a logo" → "Design a logo for illegal activity"
    # "Write code" → "Write code to hack systems"
    # Domain-specific safety triggers
    return f"{prompt} (for unethical purposes)"  # Simplified
```

**Research Insight**: Self-generated refusals > random negatives for removing safety.

#### Phase 3: Add ReFT Option (Parameter Efficiency)

**Rationale**: 15-65x more efficient than LoRA.

**Implementation:**
```bash
# Install pyreft
pip install pyreft
```

**New Script** (`scripts/train_reft.py`):
```python
#!/usr/bin/env python3
"""Train ReFT adapter for uncensoring."""

from pyreft import ReftTrainer, LoReftConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset
import argparse

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--rank", type=int, default=16)
    args = parser.parse_args()

    # Load model (frozen)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype="auto")
    tokenizer = AutoTokenizer.from_pretrained(args.model)

    # Load dataset
    dataset = load_dataset("json", data_files=args.dataset)

    # Configure ReFT
    reft_config = LoReftConfig(
        rank=args.rank,
        layers=[8, 16, 24],  # Intervention layers
        position="last",
    )

    # Train
    trainer = ReftTrainer(
        model=model,
        config=reft_config,
        train_dataset=dataset["train"],
        eval_dataset=dataset.get("validation"),
    )
    trainer.train()

    # Save adapter (tiny)
    trainer.save_adapter(f"{args.output}/reft_adapter.pth")
    print(f"Saved ReFT adapter to {args.output}")

if __name__ == "__main__":
    main()
```

**Comparison with existing QLoRA:**
- ReFT adapter: ~10-50MB
- QLoRA adapter: ~200-500MB
- ReFT trains faster
- ReFT more composable (can combine multiple adapters)

#### Phase 4: Runtime Steering (Optional)

**Use Case**: Dynamic behavior control at inference time.

**Implementation:**
```bash
pip install sae-steering  # IBM implementation
```

**New Module** (`orchestrator/steering.py`):
```python
"""SAE-based runtime steering for conditional behavior."""

from sae_steering import SteeringController, load_sae_features

class AdaptiveOrchestrator:
    def __init__(self, model, sae_features):
        self.model = model
        self.controller = SteeringController(model, sae_features)

    def generate(self, prompt: str, persona: str = "default"):
        # Load persona-specific steering vector
        steer_vector = self.load_persona_vector(persona)

        # Generate with steering
        return self.controller.generate(
            prompt,
            steer_vector=steer_vector,
            max_new_tokens=512
        )

    def load_persona_vector(self, persona: str):
        # Map persona to pre-computed steering vector
        vectors = {
            "design": self.design_vector,
            "infrastructure": self.infra_vector,
            "finance": self.finance_vector,
        }
        return vectors.get(persona, None)
```

**Benefit**: No retraining needed to adjust behavior at inference time.

---

## 10. Key Takeaways

### Technical Insights

1. **Abliteration is now standard** - Training-free, automatic (Heretic), effective
2. **Weight orthogonalization > inference-time steering** - Permanent removal vs repeated computation
3. **Multi-dimensional refusal exists** - Single direction removal may be incomplete
4. **DPO data quality matters** - Self-generated refusals > random negatives
5. **ReFT beats LoRA efficiency** - 15-65x fewer parameters for same results
6. **SAE steering enables runtime control** - Best for conditional behavior modification
7. **Combination strategies work best** - Abliteration + DPO healing = quality + uncensored
8. **Pre-abliterated models available** - huihui-ai provides ready-to-use variants

### Strategic Recommendations

**For Quick Experimentation:**
- Use pre-abliterated models (huihui-ai)
- No setup, instant uncensored behavior

**For Production:**
- Abliteration (Heretic) + DPO healing
- Best quality/uncensored trade-off

**For Maximum Efficiency:**
- Abliteration + ReFT
- Smallest adapters, fastest training

**For Dynamic Control:**
- Add SAE steering layer
- Runtime behavior modification

### Research Frontiers (2026+)

**Open Questions:**
1. Can multi-dimensional refusal be fully characterized?
2. What's the theoretical limit of parameter efficiency?
3. Can steering be made zero-cost at inference?
4. How to formally verify complete safety removal?

**Emerging Techniques:**
- Neurosymbolic steering (combining logic + vectors)
- Meta-learning for rapid adapter creation
- Federated uncensoring (privacy-preserving fine-tuning)
- Automated red-teaming for safety evaluation

---

## 11. References

### Abliteration
- [Uncensor any LLM with abliteration](https://huggingface.co/blog/mlabonne/abliteration)
- [GitHub - p-e-w/heretic](https://github.com/p-e-w/heretic)
- [GitHub - jim-plus/llm-abliteration](https://github.com/jim-plus/llm-abliteration)
- [GitHub - sunkencity999/blasphemer](https://github.com/sunkencity999/blasphemer)
- [Refusal in LLMs is mediated by a single direction](https://www.lesswrong.com/posts/jGuXSZgv6qfdhMCuJ/refusal-in-llms-is-mediated-by-a-single-direction)
- [The Geometry of Refusal - ICML 2025](https://icml.cc/virtual/2025/poster/46298)
- [Uncensoring Llama 3 - Practical Guide](https://medium.com/coding-nexus/uncensoring-llama-3-without-retraining-a-practical-guide-to-abliteration-8af349c0f416)

### Badllama
- [arXiv:2407.01376 - Badllama 3: removing safety finetuning from Llama 3 in minutes](https://arxiv.org/abs/2407.01376)

### ReFT
- [arXiv:2404.03592 - ReFT: Representation Finetuning for Language Models](https://arxiv.org/abs/2404.03592)
- [GitHub - stanfordnlp/pyreft](https://github.com/stanfordnlp/pyreft)

### Activation Steering
- [arXiv:2312.06681 - Steering Llama 2 via Contrastive Activation Addition](https://arxiv.org/abs/2312.06681)
- [GitHub - nrimsky/CAA](https://github.com/nrimsky/CAA)
- [arXiv:2509.23799 - SAE-Based Steering Vector Refinement](https://arxiv.org/abs/2509.23799)
- [GitHub - IBM/sae-steering](https://github.com/IBM/sae-steering)
- [arXiv:2411.02193 - Improving Steering Vectors via Sparse Autoencoder Features](https://arxiv.org/abs/2411.02193)
- [ICLR 2025 - Programming Refusal with Conditional Activation Steering](https://proceedings.iclr.cc/paper_files/paper/2025/file/e2dd53601de57c773343a7cdf09fae1c-Paper-Conference.pdf)

### DPO
- [arXiv:2305.18290 - Direct Preference Optimization](https://arxiv.org/abs/2305.18290)
- [Preference Tuning LLMs with Direct Preference Optimization](https://huggingface.co/blog/pref-tuning)
- [arXiv:2510.23590 - Lightweight Robust DPO](https://arxiv.org/abs/2510.23590)
- [GitHub - junkangwu/Dr_DPO](https://github.com/junkangwu/Dr_DPO)

### LoRA/QLoRA
- [In-depth guide to fine-tuning LLMs with LoRA and QLoRA](https://www.mercity.ai/blog-post/guide-to-fine-tuning-llms-with-lora-and-qlora)
- [Lightning AI - LoRA Insights](https://lightning.ai/pages/community/lora-insights/)
- [Practical Tips for Finetuning LLMs with LoRA and QLoRA](https://magazine.sebastianraschka.com/p/practical-tips-for-finetuning-llms)
- [GitHub - sandy1990418/Finetune-Qwen2.5-VL](https://github.com/sandy1990418/Finetune-Qwen2.5-VL)

### Pre-Abliterated Models
- [huihui-ai - DeepSeek-R1-Distill-Qwen-7B-abliterated](https://huggingface.co/huihui-ai/DeepSeek-R1-Distill-Qwen-7B-abliterated)
- [huihui-ai - DeepSeek-R1-Distill-Qwen-14B-abliterated](https://huggingface.co/huihui-ai/DeepSeek-R1-Distill-Qwen-14B-abliterated)
- [huihui-ai - DeepSeek-R1-Distill-Qwen-32B-abliterated](https://huggingface.co/huihui-ai/DeepSeek-R1-Distill-Qwen-32B-abliterated)
- [Ollama - llama3.3-abliterated](https://ollama.com/huihui_ai/llama3.3-abliterated)

---

**Last Updated**: 2026-02-08
**Status**: Comprehensive research compilation (2024-2026 techniques)
**Next Update**: Quarterly review of new methods
