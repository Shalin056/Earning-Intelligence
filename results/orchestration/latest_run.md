# LangGraph run `20261218-200734-ca3a31`

**Status:** success  
**Selected model:** `full_pca_xgb`  
**Path:** check_data → check_features → evaluate_candidate → train_final → report  
**Checkpoints recorded:** 7

| Node | Decision | Details |
|---|---|---|
| check_data | data passed quality gate | ok=True, fixable=True, rows=3535, tickers=474, date_min=2021-09-13, date_max=2025-05-15, reason=None |
| check_features | embeddings usable: full candidate ladder | embedding_dims=768, reasons=[], ladder=['full_pca_xgb', 'full_pca_logreg', 'combined_logreg', 'text_logreg'] |
| evaluate_candidate | full_pca_xgb PASSED gate | auc=0.5235, ci_low=0.5033, ci_high=0.5444, threshold=0.52 |
| train_final | trained full_pca_xgb | status=success, rows=3535 |
| report | run finished: success |  |
