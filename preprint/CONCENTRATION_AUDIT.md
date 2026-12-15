# Measurement correction: output concentration

Recorded November 4, 2026 during preparation of the review preprint.

The historical ablation output-concentration metric is not valid evidence for output selectivity. Its zero-effect behavior contaminates both the old ablation claims and the new exploratory concentration analyses. This is a measurement defect, not merely statistical uncertainty.

## Defect and evidence

`CH1/ch1_ablate.py` computes `q = abs(delta_logp) / max(sum(abs(delta_logp)), 1e-30)` and `C = 1 + sum(q * log(max(q, 1e-30))) / log(V)`. An exactly zero effect yields `q = 0` and `C = 1`, the highest concentration. A normalized effect distribution is actually undefined in that case.

Events selected as firings in the original pool are evaluated again in shorter windows. Some features stop firing there, so the intervention subtracts zero. The pipeline averages these windows together with nonzero interventions. Saved `still_fires` values identify how often features remain active.

The five audited cells have Spearman correlations of 0.99967 to 0.99997 between concentration and the fraction no longer firing. Each cell includes 8 to 24 features that never fire in its ablation windows; all have concentration exactly 1. Repeated-run agreement therefore does not validate this metric's intended interpretation.

The reproducible audit is `tests_confirm/concentration_audit.py`. Exact counts, source hashes and correlations are in `preprint/data/concentration_audit.json`. No model was rerun. The audit requires the original `.npz` files, which are outside the compact figure/table package.

## Consequences

- Withdraw the size-output-concentration reversal and concentration-specific CH1/CH2 interpretations, including Llama replications.
- Withdraw concentration-dependent geometry decoding, new concentration-transfer scores and the new FNL-concentration comparison. Their arithmetic can be reproducible while their outcome is invalid.
- Preserve original files and recorded prediction verdicts as historical artifacts. Mark affected ledger rows and warn on older narrative summaries. Mixed rows can contain unaffected outcomes.
- Retain the central size–geometry, size–token-entropy, rated abstraction and explanation-quality evidence. These calculations do not use ablation concentration. The five remaining transfer targets also do not use it.

For positive firing fractions `p`, `(mean_C - (1-p))/p` is an algebraic sensitivity under the assumption that every non-firing window contributes exactly 1. It is not a validated repair: saved averages do not establish every event's numerical behavior or resolve the changed-context estimand. No corrected concentration findings are claimed.

A future intervention study should store event-level activation, effect magnitude and valid concentration, report zero-effect frequency separately, and define the nonzero-effect eligibility rule before analysis. Such a study is outside the frozen scope of this preprint.
