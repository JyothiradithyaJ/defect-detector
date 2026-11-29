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
