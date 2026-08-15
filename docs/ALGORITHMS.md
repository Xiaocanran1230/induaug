# Algorithms

This document defines InduAug's algorithms, invariants, and claim boundaries. Symbols describe the reference implementation; production deployments should recalibrate all thresholds on their own training and validation distributions.

## 1. Structured industrial condition

A generation request is represented as

\[
c=(p, r, m, q, d, s, b, \ell, k, \mu),
\]

where \(p\) is product, \(r\) part, \(m\) material, \(q\) process, \(d\) defect class, \(s\in[0,1]\) severity, \(b\) a normalized target box, \(\ell\) lighting, \(k\) camera, and \(\mu\) extensible metadata. The condition is deliberately structured: downstream rules can reject an impossible material–process–defect combination without parsing free text.

`DefectCondition.cell_key()` discretizes severity, location, and size for coverage accounting. This is an interpretable grid, not a learned causal model.

## 2. CPU few-shot residual generator

`ResidualFewShotGenerator` provides a transparent reference that can run without a GPU.

### 2.1 Fitting

For each defect class, the generator estimates robust distributions over normalized area and aspect ratio. Given real box width \(w_i\), height \(h_i\), and image area \(A_i\), it stores

\[
a_i=\log\frac{w_i h_i}{A_i}, \qquad r_i=\log\frac{w_i}{h_i}.
\]

The centers are medians. Scales use a median absolute deviation with a non-zero floor so that one-shot classes remain numerically valid.

### 2.2 Synthesis

For a selected real seed \(x\), the high-frequency residual is

\[
\rho=x-G_\sigma(x),
\]

where \(G_\sigma\) is a Gaussian low-pass filter. A soft saliency mask is constructed from the residual magnitude:

\[
\alpha=\operatorname{clip}\left(\frac{|\rho|-Q_\tau(|\rho|)}{\operatorname{std}(|\rho|)+\epsilon},0,1\right).
\]

The residual and mask are jointly resized and rotated. They are composed onto a compatible normal image \(n\):

\[
\tilde{x}=\operatorname{clip}(n+g(s)\,\alpha\odot\rho,0,1),
\qquad g(s)=0.55+1.25s.
\]

If no normal image is supplied, a strongly low-pass-filtered seed is used as an explicit fallback. This fallback is suitable for demonstrations, not as evidence of production realism.

The output always contains synchronized image, soft mask, box, condition, source IDs, and transformation provenance.

## 3. Conditional latent DiT

`IndustrialDiT` is an optional PyTorch reference architecture for users who have a compatible latent codec and licensed training data.

### 3.1 Condition encoder

Each categorical field is embedded separately. Continuous controls—severity and normalized geometry—are passed through an MLP. Their sum produces a condition vector \(e_c\):

\[
e_c=\sum_j E_j[c_j] + \operatorname{MLP}(c_{\text{continuous}}).
\]

A sinusoidal diffusion-time embedding \(e_t\) is added to form the modulation vector \(e=e_c+e_t\).

### 3.2 Token interactions

The noisy latent is patchified into tokens. Every transformer block applies:

1. AdaLN-Zero self-attention conditioned on \(e\);
2. cross-attention to reference-image tokens, when a few-shot reference is present;
3. AdaLN-Zero feed-forward transformation;
4. a low-rank residual adapter for efficient domain specialization.

A spatial control map is patch-embedded and added to the image tokens. It can encode a target mask, region of interest, or other dense constraint.

The model predicts both diffusion noise \(\hat\epsilon\) and mask logits \(\hat M\).

### 3.3 Diffusion schedule and sampling

For cumulative noise schedule \(\bar\alpha_t\), forward noising is

\[
x_t=\sqrt{\bar\alpha_t}x_0+\sqrt{1-\bar\alpha_t}\epsilon,
\qquad \epsilon\sim\mathcal N(0,I).
\]

`DDIMSampler` implements deterministic sampling at \(\eta=0\) and stochastic sampling at \(\eta>0\). Variances are clamped before the square root to avoid floating-point negatives.

### 3.4 Joint objective

`IndustrialDiffusionObjective` combines four terms:

\[
\mathcal L =
\lambda_\epsilon\|\epsilon-\hat\epsilon\|_2^2+
\lambda_M\operatorname{BCE}(M,\hat M)+
\lambda_B\|(1-M)\odot(\hat x_0-x_0)\|_1+
\lambda_\partial\|\nabla\sigma(\hat M)-\nabla M\|_1.
\]

The background term discourages changes outside the target region. The boundary term aligns mask edges. Neither guarantees process validity; those constraints remain explicit in the trusted gate.

## 4. Trusted quality gate

The gate separates hard industrial validity from soft quality ranking.

### 4.1 Hard rules

`IndustrialOntology` checks material, process, part, allowed location, area range, and severity range. If `hard_process_rules=True`, one process violation is sufficient to reject a sample. A missing mask or mask/box IoU below the configured threshold is also a hard rejection.

### 4.2 Interpretable scores

The following scores lie in \([0,1]\):

| Score | Meaning | Reference computation |
|---|---|---|
| process | ontology compliance | 1 if no violation, else 0 |
| geometry | agreement with real class area/aspect | robust log-space distance |
| seam | boundary compositing quality | boundary energy relative to image scale |
| contrast | defect/background effect similarity | robust distance from real contrast |
| label | mask/box synchronization | IoU between mask-derived and emitted box |
| novelty | non-duplicate but in-domain appearance | nearest descriptor similarity band |
| coverage | value of the target condition cell | supplied by coverage accounting |
| utility | downstream value estimate | optional, externally governed |

For available components \(S\), the total is a renormalized weighted mean:

\[
Q=\frac{\sum_{j\in S}w_jq_j}{\sum_{j\in S}w_j}.
\]

This avoids treating an unavailable utility estimate as zero. Samples route to `accept`, `review`, or `reject`; deterministic reason codes make decisions auditable.

### 4.3 Batch deduplication

After individual evaluation, `evaluate_batch` compares generated descriptors within the batch. Near-duplicates are rejected even if their individual scores pass. This complements, but does not replace, perceptual hashing or learned-embedding deduplication in large deployments.

## 5. Real-only gold set

`GoldSetManifest` hashes relative paths and file bytes using SHA-256. It supports:

- manifest creation and deterministic serialization;
- byte-level integrity verification;
- path and hash disjointness checks against training assets;
- a manifest-level digest for experiment records.

The gold set must not supply seeds, reference latents, quality-gate fitting data, utility features, generation prompts, or blind-spot conditions. Production failures may drive new training data only when they originate outside the sealed evaluation set.

## 6. Failure-driven active augmentation

### 6.1 Blind-spot discovery

Failure features are robust-scaled and clustered with DBSCAN. For a cluster \(C\), the detector computes weighted error mass

\[
E_C=\frac{1}{|C|}\sum_{i\in C} w_{\text{type},i}\,w_{\text{business},i}\,(1-\operatorname{confidence}_i).
\]

Let \(n_C\) be failure count and \(r_C\) the count of real reference samples in the representative condition cell. Priority is

\[
P_C=E_C\log(1+n_C)\left(1+\frac{1}{\sqrt{1+r_C}}\right).
\]

Noise points are represented as singleton blind spots rather than silently discarded.

### 6.2 Budgeted allocation

`GenerationPolicySolver` assigns at least one sample to the highest-priority feasible blind spots, then distributes the remaining integer budget in proportion to priority adjusted for estimated difficulty. It records a maximum synthetic ratio on every plan item.

The solver is a deterministic bounded heuristic, not a proof of globally optimal experimental design.

### 6.3 Negative-transfer fuse

`NegativeTransferFuse` compares augmented performance with a real-only baseline on the sealed real set. If the drop exceeds a threshold for a configured number of consecutive rounds, it returns a trip signal. A caller should then quarantine the newest synthetic batch, restore the real-only baseline, and investigate route-level causes.

## 7. End-to-end round

```text
INPUT: production failure records F, budget B, random generator R
1. blind_spots <- detect_and_rank(F)
2. plan        <- allocate(blind_spots, B)
3. candidates  <- generate(plan, R)
4. decisions   <- trusted_gate(candidates)
5. return candidates, decisions, provenance
6. train a downstream candidate only from accepted assets
7. evaluate against the unchanged real-only gold set
8. invoke the negative-transfer fuse before promotion
```

## 8. Reproducibility checklist

- Pin the repository commit, dependency lock, random seed, dataset manifest, ontology version, and gate policy.
- Record every source ID and transformation in sample provenance.
- Keep real-only and augmented model runs identical except for training assets.
- Report the number of real and synthetic samples per condition, not only aggregate ratios.
- Publish confidence intervals or repeated-seed variance for downstream metrics.
- Do not claim utility from visual examples alone.

## 9. Claim boundaries

InduAug does not claim that a high gate score proves causal downstream improvement, that a generic ontology captures all manufacturing physics, or that synthetic data can replace real-only evaluation. The quality gate is a risk-control layer; downstream value remains an empirical question measured on unchanged real data.
