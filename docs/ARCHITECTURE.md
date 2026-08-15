# Architecture

InduAug keeps generation, validation, evaluation, and feedback loosely coupled so that each part can be replaced without weakening the data-governance invariants.

## Package map

```text
src/induaug/
├── generation/     few-shot generator interface and CPU residual baseline
├── models/         optional conditional DiT, schedule, sampler, objective, codec protocol
├── evaluation/     trusted gate, utility study, gold-set manifest
├── active/         blind-spot detector, budget solver, safety fuse, loop
├── ontology.py     explicit industrial compatibility and geometry rules
├── types.py        shared typed contracts
├── config.py       YAML-to-component construction
└── cli.py          inspect-config, seal-goldset, and demo commands
```

## Trust boundaries

```mermaid
flowchart TB
    subgraph Train["Mutable training domain"]
      A["Real train seeds"] --> G["Generator"]
      G --> Q["Trusted gate"]
      Q --> T["Training pool"]
      P["Production failures"] --> B["Blind-spot analysis"] --> G
    end

    subgraph Eval["Sealed evaluation domain"]
      M["SHA-256 manifest"] --> R["Real-only gold set"]
      R --> E["Downstream evaluation"]
    end

    T --> E
    E --> S["Promotion or safety fuse"]
    R -. "never used for generation or fitting" .-> X["Blocked path"]
```

The gold-set boundary is the central invariant. Evaluation outputs may determine promotion or rollback. Gold samples, labels, embeddings, crops, and per-sample errors must not flow back into generation.

## Extension points

- Implement `FewShotGenerator` to add a diffusion, GAN, 3D, or vendor-backed generator.
- Add ontology rules while preserving deterministic reason codes.
- Supply an external utility estimator fitted only on training/validation experiments.
- Implement a `LatentCodec` adapter around a legally distributable VAE.
- Replace the allocation heuristic with contextual bandits or Bayesian design while retaining budget and synthetic-ratio constraints.

## Expected artifacts

Each augmentation round should persist:

1. source and configuration manifests;
2. generated images and synchronized labels;
3. provenance records;
4. gate score vectors and reason codes;
5. accepted, review, and reject partitions;
6. downstream experiment ID and gold-set manifest digest;
7. safety-fuse outcome.

InduAug leaves the artifact store and experiment tracker to the integrator. The reference code returns ordinary dataclasses and JSON-compatible metadata to keep integrations simple.
