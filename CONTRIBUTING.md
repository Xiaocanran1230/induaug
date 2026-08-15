# Contributing to InduAug

Thank you for helping improve evidence-driven industrial data augmentation.

## Before opening an issue

- Search existing issues and discussions.
- Remove confidential images, customer names, factory identifiers, and credentials.
- For a bug, include a minimal reproducible example, environment details, expected behavior, and actual behavior.
- For a benchmark claim, identify the real/synthetic split, gold-set isolation method, downstream model, metric, and repeated seeds.

## Development setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,model]"
python -m unittest discover -s tests -v
ruff check .
```

PyTorch is optional for most modules. CPU-only contributions should not introduce a mandatory accelerator dependency.

## Pull requests

1. Keep the change focused and explain its risk boundaries.
2. Add or update tests for behavior changes.
3. Update documentation when public APIs, algorithms, defaults, or assumptions change.
4. Preserve synchronized image/mask/box outputs and sample provenance.
5. Never fit from or condition on the real-only gold set.
6. Do not add proprietary datasets, model weights, generated customer content, or unclear-license assets.

Every contribution is submitted under the Apache License 2.0. By contributing, you represent that you have the right to provide the contribution under that license.

## Code style

- Support Python 3.9 and later.
- Use type hints for public interfaces.
- Prefer auditable, deterministic reason codes over opaque exceptions.
- Keep lines at or below 100 characters where practical.
- Document numerical floors, clamps, and fallback paths.

## Responsible benchmark reporting

Visual plausibility is not sufficient evidence. State whether improvements were measured on an unchanged real-only test set. Include the real sample count, synthetic sample count, synthetic ratio, gate policy, and a real-only baseline. Negative or neutral results are welcome.
