<p align="center">
  <img src="assets/induaug-banner.svg" alt="InduAug — industrial data augmentation, with evidence" width="100%">
</p>

<p align="center">
  <a href="https://www.python.org/"><img alt="Python 3.9+" src="https://img.shields.io/badge/python-3.9%2B-3776AB?logo=python&logoColor=white"></a>
  <a href="https://github.com/Xiaocanran1230/induaug/actions/workflows/ci.yml"><img alt="CI status" src="https://github.com/Xiaocanran1230/induaug/actions/workflows/ci.yml/badge.svg"></a>
  <a href="LICENSE"><img alt="Apache-2.0 license" src="https://img.shields.io/badge/license-Apache--2.0-7D4698"></a>
  <img alt="status: alpha" src="https://img.shields.io/badge/status-alpha-F59E0B">
  <img alt="gold set isolation" src="https://img.shields.io/badge/leakage-gold--set%20isolated-10B981">
</p>

**InduAug** is a leakage-safe toolkit for few-shot industrial defect augmentation. It treats synthesis as a measurable data-engineering loop—not just an image-generation task.

The repository contains four composable capabilities:

- **Generate:** a transparent CPU residual baseline and an optional conditional latent DiT reference implementation.
- **Gate:** hard process constraints plus interpretable geometry, seam, contrast, label, novelty, coverage, and utility scores.
- **Diagnose:** cluster model failures, identify under-covered condition cells, and allocate a bounded generation budget.
- **Verify:** seal a real-only evaluation set with SHA-256 manifests and prevent train/test overlap.

> [!IMPORTANT]
> InduAug ships algorithms, interfaces, tests, and a synthetic toy demo. It does **not** include pretrained weights, proprietary data, or a pretrained image codec.

## Why InduAug?

Conventional augmentation changes pixels. InduAug targets a harder question: **does the generated sample safely improve a downstream industrial model?** Its design keeps process validity, annotation consistency, data lineage, negative transfer, and test-set leakage visible throughout the loop.

```mermaid
flowchart LR
    A["Few-shot real train seeds"] --> B["Condition-aware generator"]
    K["Product · part · material · process · defect"] --> B
    B --> C["Image + mask + box + provenance"]
    C --> D{"Trusted quality gate"}
    D -->|accept| E["Downstream training pool"]
    D -->|review| R["Human review queue"]
    D -->|reject| X["Quarantine"]
    E --> F["Real-only gold-set evaluation"]
    F --> G["False negative · false positive · OOD"]
    G --> H["Blind-spot detector"]
    H --> I["Budgeted generation policy"]
    I --> B
    F --> J{"Negative-transfer fuse"}
    J -->|regression| X
```

## Quick start

```bash
git clone https://github.com/Xiaocanran1230/induaug.git
cd induaug
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

Inspect the example industrial ontology and gate policy:

```bash
induaug inspect-config --config configs/default.yaml
```

Run the dependency-light end-to-end demo. It creates synthetic grayscale panels, injects scratches, runs failure-driven generation, and writes auditable decisions:

```bash
induaug demo --config configs/default.yaml --budget 12 --output outputs/demo
```

Optional latent-model components require PyTorch:

```bash
pip install -e ".[model]"
```

## Core APIs

```python
import numpy as np

from induaug.evaluation import TrustedQualityGate
from induaug.generation import ResidualFewShotGenerator

generator = ResidualFewShotGenerator().fit(train_seeds, normal_images)
gate = TrustedQualityGate(ontology).fit(train_seeds)

samples = generator.generate(condition, count=32, rng=np.random.default_rng(3407))
decisions = gate.evaluate_batch(samples)
accepted = [sample for sample, result in zip(samples, decisions) if result.route.value == "accept"]
```

Seal a real-only evaluation set before model development:

```bash
induaug seal-goldset \
  --root data/gold \
  --pattern '**/*.png' \
  --output artifacts/goldset.manifest.json
```

See [`examples/minimal_pipeline.py`](examples/minimal_pipeline.py) for a complete programmatic pipeline.

## What is implemented?

| Component | Implementation | Runtime |
|---|---|---:|
| Few-shot residual synthesis | Geometry-aware high-frequency residual transfer | CPU |
| Structured condition schema | Product–part–material–process–defect–severity | CPU |
| Conditional latent DiT | AdaLN-Zero, reference cross-attention, spatial control, adapters | PyTorch |
| Joint objective | Noise, mask, background preservation, boundary alignment | PyTorch |
| Trusted quality gate | Hard rules + seven interpretable soft scores | CPU |
| Gold-set sealing | SHA-256 manifest, integrity and disjointness checks | CPU |
| Blind-spot discovery | Failure clustering + condition coverage accounting | CPU |
| Generation planning | Priority-aware bounded allocation | CPU |
| Safety fuse | Consecutive real-set regression rollback signal | CPU |

Detailed equations, assumptions, and pseudocode are in [`docs/ALGORITHMS.md`](docs/ALGORITHMS.md). System boundaries are in [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

## Leakage rules

1. Fit generators, gates, thresholds, and utility estimators on **training/validation data only**.
2. Seal the real-only gold set before tuning and verify its manifest before every evaluation.
3. Never use gold-set labels, embeddings, crops, or failure records as generation conditions.
4. Run deduplication against train seeds and enforce ID/hash disjointness across all splits.
5. Treat synthetic gains as valid only when measured on the unchanged real-only gold set.

## Testing

```bash
python -m unittest discover -s tests -v
```

The tests cover condition validation, ontology rules, synchronized labels, gate routing, active allocation, gold-set integrity, DiT shapes, the joint objective, and DDIM sampling.

## Scope and limitations

- The CPU generator is an interpretable reference baseline, not a photorealistic foundation model.
- The DiT module provides model architecture and training mechanics; users must supply a legally usable dataset and compatible latent codec.
- Quality thresholds are dataset-dependent. Calibrate them on held-out validation data rather than copying defaults into production.
- Synthetic data can cause negative transfer. Keep a real-only baseline, cap the synthetic ratio, and activate the safety fuse.
- Domain experts remain responsible for ontology rules and ambiguous-sample review.

## Community

Bug reports, new industrial constraint rules, generator adapters, evaluation protocols, and reproducible benchmarks are welcome. Read [`CONTRIBUTING.md`](CONTRIBUTING.md) before opening a pull request. Security issues should follow [`SECURITY.md`](SECURITY.md).

## License

Licensed under the [Apache License 2.0](LICENSE).
