# Mineral routing audit

Python source for auditing a classifier with two routes from a single image to a coarse mineral role. The direct head predicts roles. The second head predicts finer labels and sums probabilities by role. A scalar gate mixes those predictions before two binary verifiers can reduce the relative odds of the target role.

## Run the image-free example

Use CPython 3.10 or later on a CPU. From the repository root run:

```text
python cageo_review/review.py --synthetic-only
```

No installation, network, GPU, input files or weights are required. The example writes to standard output only. Omitting the flag runs the same example. A mismatch raises an error and produces a nonzero exit code.

```text
Ti, direct vs mapped: 0.32 vs 0.30; verified: 0.355556 vs 0.428571
Target scale 1.00: tie at g = 0.714286
Target scale 0.75: tie at g = 0.468750
Synthetic identities, crossings and subgroup bounds: OK
```

The two invented vectors are (0.20, 0.32, 0.25, 0.23) and (0.60, 0.30, 0.05, 0.05) in target, titanium-bearing interference, gangue, metallic-interference order. The script checks a log-loss identity, verified mixture reweighting, a reversal of the probability ordering for a non-target class and two decision boundaries. Target scale 0.50 is used for reversal, not for the second boundary. A separate ten-item counting example shows why aggregate recall does not determine subgroup recall. These are synthetic calculations, not model predictions. The example is independent of the training code.

## Inspect the implementation

* [Model](scripts/hrgv_network.py), [role mapping](scripts/mineral_hierarchy.py) and [training entry point](scripts/train_hrgv_mineral_classifier.py). The regret-supervised configuration changes both the gate objective and the gradient path. The reference uses the same inference structure.
* [Runner](scripts/run_rsg_hrgv_experiments.py) and [grouping](scripts/build_source_holdout_manifest.py). Grouping uses normalized credit strings, not verified personal identities.
* [Paired analysis](scripts/analyze_rsg_hrgv_experiment.py), [cluster resampling](scripts/analyze_paired_cluster_statistics.py), [ablation analysis](scripts/analyze_rsg_theory_ablation.py) and [gate diagnostics](scripts/analyze_rsg_gate_reliability.py). Some analysis utilities consume additional intermediate files; they do not run on the synthetic example.

For a command preview only, leave the placeholders intact:

```text
python scripts/run_rsg_hrgv_experiments.py --manifest INPUT.csv --dataset-root IMAGES --output-root NEW_OUTPUT --stage formal --config hrgv_reference --config rsg_complete --device cuda --dry-run
```

The runner prints commands for both configurations and three seeds. It defaults to EfficientNet-B0; the alternative is `--backbone resnet50`. The dry run is not a training result. Actual model work requires a separate environment, compatible PyTorch and torchvision wheels, and data you are entitled to use. See [training dependencies](requirements-training.txt). For the CUDA build install compatible wheels first, then run `python -m pip install -r requirements-training.txt`. Model code may fetch pretrained weights. Memory and runtime depend on the backbone, batch size and input dimensions.

## Using your own authorized inputs

The training loader expects a UTF-8 CSV with columns `image_id`, `relative_path`, `mineral_label`, `four_class_label`, `four_class_id`, `mindat_photo_id` (legacy source ID field), `split_group_id`, and `split`. Use trusted relative paths under your own image root. Each fine label must map to a single role. Roles in index order 0–3 are `target_mineral`, `ti_bearing_negative`, `gangue_negative`, `metallic_hard_negative`. Keep duplicate groups together across train, val and test partitions. Supply a fresh output path. Use each script's `--help` for required flags. Do not enable execution unless your data, compute and output settings are ready.

Training can produce checkpoints, metrics and per-image predictions. The error-analysis utility can also produce contact sheets; treat all such outputs as private until independently cleared. For a paired analysis, point `scripts/analyze_rsg_hrgv_experiment.py` at a matching backbone run directory using `--training-root`, `--output-dir`, `--stage formal` and repeated `--config` choices. It expects matched run folders with metrics and predictions, and writes summary tables and resampling contrasts. These procedures are not a claim of independent experimental replication.

## Scope and license

This is a source-only release. It contains no photographs, image manifests, experiment summaries, trained weights, individual predictions, or manuscript files. No access to third-party data is granted. The synthetic demonstration verifies algebra only; it cannot reproduce empirical estimates or uncertainty intervals. The dependency list is not a full historical environment lock.

Original software and accompanying software documentation: [MIT](LICENSE), copyright (c) 2026 bobking88. External packages, weights and any third-party materials remain subject to their own terms. Use GitHub Issues for software questions; please do not attach images, personal information or restricted data.
