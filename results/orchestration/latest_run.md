# LangGraph run `20261218-215417-1eba46`

**Status:** success  
**Selected model:** `full_pca_logreg`  
**Path:** check_data → check_features → evaluate_candidate → next_candidate → evaluate_candidate → train_final → report  
**Checkpoints recorded:** 9

| Node | Decision | Details |
|---|---|---|
| check_data | data passed quality gate | ok=True, fixable=True, rows=3535, tickers=474, date_min=2021-09-13, date_max=2025-05-15, reason=None |
| check_features | embeddings usable: full candidate ladder | embedding_dims=768, reasons=[], ladder=['full_pca_xgb', 'full_pca_logreg', 'combined_logreg', 'text_logreg'] |
| evaluate_candidate | full_pca_xgb FAILED gate | auc=0.5159, ci_low=0.4958, ci_high=0.5373, threshold=0.52 |
| next_candidate | falling back from full_pca_xgb to full_pca_logreg | reason=previous candidate failed the quality gate |
| evaluate_candidate | full_pca_logreg PASSED gate | auc=0.5335, ci_low=0.5121, ci_high=0.5544, threshold=0.52 |
| train_final | trained full_pca_logreg | status=success, rows=3535 |
| report | run finished: success |  |
