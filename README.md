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

## Which errors could a change of gate correct?

Run the following from the repository root with CPython 3.10+ (standard library only).

```text
python cageo_review/gate_audit.py cageo_review/synthetic.csv
python -m unittest discover -s cageo_review -v
```

The four invented rows give 1 correct decision, 1 impossible error and 2
recoverable errors. At most 3 roles and 3 binary memberships can be correct.
The second row can change its role without changing membership. The last
row has an interior winner different from both endpoint winners.

Supply one CSV schema per call and one row per image and seed. Use role codes
`T, Ti, G, Met` (also the tie priority); only T enters the shortlist.
`true` is the recorded role and `pred` the final role after verification.
An optional `reference` column supplies an already paired comparator's final
role. Match records by protocol, seed and image before creating this column.
Do not treat repeated predictions of one photograph as independent specimens.

* **Only winning labels available:** use `true,pred,mapped,direct,v_Ti,v_Met`.
  The last two fields are target probabilities for the two verifiers, not
  their penalties. A common non-target winner persists. For a common T winner
  require both recorded scores strictly above 0.50 to avoid rounding ties.
  The accuracy ceiling is 1 minus certified_errors / rows. Unresolved errors
  are not necessarily recoverable. This assumes unit-strength, target-only
  penalties as in the manuscript.
* **Full branch vectors:** use the columns in synthetic.csv. Each m_ or d_
  block is a pre-verification role distribution. The direct weight is gate;
  eta is the fixed total penalty from both verifiers in [0,2]. Scale T in
  both vectors by exp(-eta). The positive common normalizer does not affect
  the winner. For each candidate intersect its pairwise winning intervals
  with [0,1]. The class is reachable iff the intersection is nonempty.
  Breakpoints use fractions of supplied decimal scores and the floating-point
  scale. Check near-ties against original precision; a disagreement with pred
  raises an error. Do not reconstruct missing vectors from winning labels.

Full-vector oracle_hits counts pairs where the recorded class can win.
membership_oracle_hits instead requires any winner on the correct side of
the T/non-T distinction. These are separate, label-informed ceilings with a
free weight per pair, not the performance of a trained common gate. With a
reference column, membership_change counts the net change in correct binary
decisions, not the change in list size. All outputs are counts, not intervals.

## Scope and license

This is a source-only release. It contains no photographs, image manifests, experiment summaries, trained weights, individual predictions, or manuscript files. No access to third-party data is granted. The synthetic demonstration verifies algebra only; it cannot reproduce empirical estimates or uncertainty intervals. The dependency list is not a full historical environment lock.

Original software and accompanying software documentation: [MIT](LICENSE), copyright (c) 2026 bobking88. External packages, weights and any third-party materials remain subject to their own terms. Use GitHub Issues for software questions; please do not attach images, personal information or restricted data.
