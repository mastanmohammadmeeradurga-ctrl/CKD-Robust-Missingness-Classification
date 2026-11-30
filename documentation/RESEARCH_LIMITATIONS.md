# Research limitations and publication scope

- All distributed datasets and reported repository runs are synthetic. No independent hospital cohort or clinical diagnostic validation is supplied.
- The supplied manuscript reports 86.37% accuracy and 0.9425 ROC-AUC on a different unavailable original dataset. The archived Stage 1 simulation achieves 69.595% and 0.7663727103398663. Never replace one with the other or compare them as a paired improvement.
- Stages 2/3 repeatedly examine the earlier test set. Stage 3 summaries explicitly label its calibration/threshold analyses exploratory, with additional reuse of validation data.
- Stage 5 selects logistic regression, not a stacked model, by its validation rule. Stage 6 selects a robustness-weighted blend. Stage 7 freezes per-model thresholds on clean validation data and evaluates eight predefined configurations.
- Stage 7 means include three synthetic cohorts, one with increased measurement noise. Its primary Holm family concerns H versus A/B at four missingness levels on the two ordinary-noise cohorts (16 tests). The high-noise cohort is exploratory. An aggregate ranking is not prospective model selection.
- Missingness masks are simulated on seven specified lab/blood-pressure fields. These experiments do not establish robustness to clinical missing-not-at-random processes.
- The constrained XGBoost component uses positive constraints for creatinine and BUN, negative for eGFR. The blend includes unconstrained logistic regression; do not claim that the complete blend inherits all component monotonicity guarantees.
- Component SHAP describes a fitted XGBoost component, not the whole blend, causal effects, or medically validated feature importance. Selective-disagreement results are descriptive, not validated triage rules.
- No complete historical environment lock was supplied, and the experiments were not rerun for publication. Seeds are preserved but cross-version/cross-device numerical identity is not guaranteed.
- The PDF was excluded at the owner's request; Word/LaTeX sources were absent. A separate unrelated CKD-Pro comparison report was excluded because it concerns different methods and a 400-row UCI dataset.

The MIT license was added with repository-owner approval. It does not establish ownership of third-party material or clinically validate the software.
