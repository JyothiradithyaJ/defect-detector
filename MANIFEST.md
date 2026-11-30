# File Manifest

`path — purpose — key exports`

v3/config/adaptive.yaml — Configuration skeleton for adaptive prompt fusion and uncertainty calibration — YAML config with all feature flags off
v3/core/adaptive_config.py — Configuration loader and validation for adaptive settings — AdaptiveConfig, AdaptiveConfigError, AdaptiveConfigFileNotFoundError, load_adaptive_config
v3/tests/test_adaptive_config.py — Unit tests for AdaptiveConfig loader, validation, and immutability — test functions
v3/core/prompt_scoring.py — Open-vocabulary per-prompt text scoring and vocabulary aggregation — PhraseScores, VocabularyData, DefectTypeResult, score_phrases, load_vocabulary_yaml, aggregate_defect_types, compute_mean_pooled_score
v3/config/vocabulary/_example.yaml — Example schema for domain-specific prompt vocabularies — normal and defect phrase templates
v3/config/vocabulary/splicing_connectors.yaml — Domain vocabulary for wire-harness and splicing connectors inspection — natural sentences with {object} placeholders
v3/tests/test_prompt_scoring.py — Unit tests for per-prompt scoring, vocabulary validation, and type aggregation — test functions
v3/core/uncertainty.py — Label-free uncertainty estimation (prompt, augmentation, branch) and normal calibration scaler — prompt_dispersion, augmentation_dispersion, branch_disagreement, UncertaintyScaler
v3/tests/test_uncertainty.py — Unit tests for label-free uncertainty signals and scaler bounds/clipping — test functions
v3/core/adaptive_fusion.py — Adaptive DINO and CLIP reliability-weighted score and map fusion — FusedScoreResult, AdaptiveFuser, uncertainties_to_reliabilities
v3/tests/test_adaptive_fusion.py — Unit tests for AdaptiveFuser, weight clamping, sum preservation, and error handling — test functions
v3/core/uncertain_calibration.py — Uncertainty-scaled temperature probability calibration — UncertainCalibrator, compute_nll
v3/core/conformal.py — Split conformal prediction distribution-free threshold with finite-sample guarantees — ConformalResult, conformal_threshold
v3/core/decide_review.py — Decision wrapper routing high-uncertainty borderline outcomes to REVIEW — decide_with_review
v3/tests/test_uncertain_calibration.py — Unit tests for UncertainCalibrator and NLL non-increasing optimization — test functions
v3/tests/test_conformal.py — Unit tests for conformal thresholds and 2000-trial exchangeable coverage guarantee — test functions
v3/tests/test_decide_review.py — Unit tests for decide_with_review and REVIEW verdict contract validation — test functions
v3/core/uncertainty_metrics.py — Pure metrics for uncertainty, selective classification, Brier score, and AURC — brier_score, negative_log_likelihood, risk_coverage_curve, defect_type_recall_at_frr, uncertainty_error_auroc, empirical_false_reject_rate, defect_type_top1_accuracy, review_rate, reliability_diagram_bins, spearman_correlation
v3/core/bootstrap.py — Pure paired bootstrap difference and confidence interval resampling — BootstrapResult, paired_bootstrap, macro_paired_bootstrap
v3/eval/step7_adaptive_eval.py — Evaluation driver for adaptive prompt fusion, paired bootstrap, and recomputed baseline checks — main, load_baseline_results, check_all_off_baseline_diff, print_comparison_table, execute_dry_run
v3/eval/step8_diagnostics.py — Diagnostic reporter computing reliability bins, score percentiles, signal correlations, effective weights, prompt winners, failure cases, and sensitivity — main, compute_category_diagnostics, execute_dry_run
v3/tests/test_uncertainty_metrics.py — Unit tests for uncertainty metrics, risk-coverage curves, and evaluation driver dry-run — test functions
v3/tests/test_bootstrap.py — Unit tests for paired bootstrap, CI brackets, zero interval guarantees, and macro aggregation — test functions
v3/tests/test_step8_diagnostics.py — Unit tests for Step 8 diagnostics, hand-computed metrics, tolerance checks, and dry-run isolation — test functions
MANIFEST.md — Project memory manifest of files added or modified — project tracking
AGENT_LOG.md — Progress reporting execution log per task — project tracking
v3/config/datasets.yaml — Proxy evaluation dataset roots and keys config — dataset keys and manifest_dir
v3/eval/proxy_datasets.py — Proxy dataset loaders matching step5 DatasetSample format — ProxyDatasetSplit, sample_references_and_calibration, load_visa_board, load_loco_dataset, load_autovi_dataset, load_pcb_type_dataset
v3/eval/proxy_manifest.py — CLI driver building proxy dataset manifest JSONs outside repo — main, load_split_by_key, build_manifest_dict
v3/tests/test_proxy_datasets.py — Synthetic tmp_path unit tests for proxy loaders and manifest CLI — test functions
v3/eval/proxy_dump.py — Proxy score dumper (.npz + .json sidecar) and --repro MVTec gate — dump_proxy_scores, run_repro_gate, main
v3/tests/test_proxy_dump.py — Synthetic stub tests for proxy_dump and --repro gate — test functions
v3/eval/proxy_analysis.py — Pure numpy/sklearn proxy evaluation analysis library and H1/H2/H3/H5/H6 CLI — conformal_tau, percentile_tau, realised_frr, ece, bootstrap_ci, paired_bootstrap_diff, review_band, load_scores, main
v3/tests/test_proxy_analysis.py — Synthetic unit tests for proxy_analysis metrics and CLI — test functions
v3/eval/proxy_dump_adaptive.py — Adaptive proxy score dumper implementing Section 0.2 contract — ProxyScoreBundle, compute_base_arrays, dump_adaptive_scores, main
v3/tests/test_proxy_dump_adaptive.py — Stub scorer tests verifying flags-OFF identity and adaptive arrays — test functions
v3/eval/typed_crops.py — Zero-shot CLIP classification on typed defect crops with 10% margin (H7) — crop_box_with_margin, extract_crop, score_samples_zero_shot, evaluate_split, main
v3/tests/test_typed_crops.py — Synthetic PIL + stub scorer tests for typed_crops — test functions
v3/eval/proxy_select.py — Offline 16-variant analysis, LOO selection, baseline gate, and fixed H2/H3 — check_baseline_gate, evaluate_all_variants, leave_one_board_out, main
v3/tests/test_proxy_select.py — Synthetic unit tests for proxy_select gate, LOO, H2, and H3 — test functions
v3/station/__init__.py — Electronics-assembly station runner package — StationRunner, load_recipe
v3/station/run.py — Station runner CLI (watch/once, review-apply, recalibrate, prepare-demo) — StationRunner, fit_conformal_tau, main
v3/station/recipes/electronics_demo.yaml — Demo station recipe for VisA pcb1 — recipe config
v3/tests/test_station.py — Synthetic CPU tests for station runner, review loop, and recalibration — test functions
v3/config/vocabulary/pcb_defects.yaml — Open-vocabulary defect phrases for 6 PCB defect classes (H7) — normal and defect templates
v3/docs/PROTOCOL_STRONG_V1.md — Addendum S0 multi-layer scoring and pose-aware rotation protocol — pre-registered rules and candidate sets
v3/config/pose_classes.yaml — Pose classification mapping objects to free-pose vs fixed-pose — pose category mapping and justifications
v3/core/dino_multilayer.py — Multi-layer DINOv2 feature extractor and pose rotation generator — MultiLayerDINOExtractor, generate_rotated_views, load_pose_classes, is_free_pose
v3/eval/ml_dump.py — Multi-layer scoring, normalization, evaluation CLI, and gate check — run_ml_eval_for_dataset, main
v3/eval/ml_clip_gate.py — Verified CLIP loader via features.py + Phase2Scorer and CLIP-only AUROC gate — build_verified_clip_scorer, run_clip_gate
v3/tests/test_dino_multilayer.py — Unit tests for multi-layer extractor, cache keys, pose classification, and rotation views — test functions
v3/tests/test_ml_dump.py — Unit tests for LOO leakage guard, multi-layer evaluation pipeline, gate check, and schema — test functions
