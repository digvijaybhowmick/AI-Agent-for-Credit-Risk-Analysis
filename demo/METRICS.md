# Credit-Risk Metrics in Plain Language

## Classification metrics

- **Accuracy:** percentage of all predictions that are correct. It can be
  misleading when defaults are rare.
- **Balanced Accuracy:** average accuracy across default and non-default
  classes; more useful for imbalanced data.
- **Precision:** among cases predicted to default, how many actually default.
- **Recall / Sensitivity / Capture Rate:** among actual defaults, how many the
  model finds.
- **Specificity:** among actual non-defaults, how many the model correctly
  identifies.
- **F1:** one score balancing precision and recall.
- **ROC AUC:** probability that a random default receives a higher risk score
  than a random non-default.
- **Gini:** `2 × ROC AUC − 1`; common in credit-risk modelling.
- **KS:** maximum separation between cumulative default and non-default score
  distributions.

## Probability metrics

- **Log Loss:** penalizes incorrect and overconfident probabilities. Lower is
  better.
- **Brier Score:** mean squared error of predicted probabilities. Lower is
  better.

## Business metrics

- **Bad Rate:** proportion of defaults in the evaluated population.
- **Approval Rate:** proportion predicted below the configured risk threshold.
- **Default Rate Approved:** observed default rate among approved cases.
- **Capture Rate:** proportion of defaults identified by the model.

## Stability metrics

- **PSI:** change in model-score distribution between two populations.
- **CSI:** change in individual feature distributions.

Typical interpretation:

| Value | Interpretation |
|---|---|
| Below `0.10` | Little change |
| `0.10` to `0.25` | Investigate |
| Above `0.25` | Material drift; retraining may be needed |

## Explainability

- **Feature Importance:** features that most affect overall predictions.
- **SHAP Summary:** direction and magnitude of feature effects across cases.
- **SHAP Dependence:** how one feature's value relates to its model effect.
- **SHAP Waterfall:** why the model produced one local prediction.

Metrics must be interpreted together. No single metric proves that a model is
fair, compliant, stable, or ready for production.
