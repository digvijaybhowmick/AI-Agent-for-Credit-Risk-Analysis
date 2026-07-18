import html
from pathlib import Path


class ReportAgent:
    def __init__(self, reports_dir):
        self.reports_dir = Path(reports_dir)

    @staticmethod
    def _table(mapping):
        return "".join(
            f"<tr><th>{html.escape(str(key))}</th>"
            f"<td>{html.escape(str(value))}</td></tr>"
            for key, value in mapping.items()
        )

    def generate(self, context):
        profile = context["profile"]
        strategy = context["strategy"]
        feature = context["feature_engineering"]
        training = context["training"]
        governance = context["governance"]
        explainability = context["explainability"]
        application_name = context.get(
            "application_name",
            "Autonomous Credit Risk Modeling Framework",
        )
        vintages = context.get("vintage_validation", {})
        model_rows = "".join(
            "<tr>"
            f"<td>{html.escape(name)}</td>"
            f"<td>{record['training_rows']:,}</td>"
            f"<td>{record['training_seconds']:.2f}s</td>"
            f"<td>{record['best_cv_score']:.4f}</td>"
            f"<td>{record['iterations_tested']}</td>"
            f"<td>{record['train_roc_auc']:.4f}</td>"
            f"<td>{record['test_roc_auc']:.4f}</td>"
            f"<td>{html.escape(str(record['hyperparameters']))}</td>"
            "</tr>"
            for name, record in training["records"].items()
        )
        decisions = self._table(feature["decisions"])
        metrics = self._table(governance["metrics"])
        plots = governance["plots"] + list(
            Path(path).name
            for path in explainability["plots"].values()
        )
        images = "".join(
            f'<figure><img src="../plots/{name}" alt="{name}">'
            f"<figcaption>{name}</figcaption></figure>"
            for name in dict.fromkeys(plots)
        )
        reasoning = "".join(
            f"<li>{html.escape(reason)}</li>"
            for reason in strategy["reasoning"]
        )
        vintage_rows = "".join(
            f"<tr><td>{html.escape(name.upper())}</td>"
            f"<td>{html.escape(result.get('status', 'UNKNOWN'))}</td>"
            f"<td>{html.escape(str(result.get('rows', '—')))}</td>"
            f"<td>{html.escape(str(result.get('drift', {}).get('score_psi', '—')))}</td>"
            f"<td>{html.escape(str(result.get('metrics', {}).get('roc_auc', '—')))}</td>"
            f"<td>{html.escape(result.get('error', ''))}</td></tr>"
            for name, result in vintages.items()
        )
        iteration_sections = "".join(
            f"<details><summary>{html.escape(name)} — "
            f"{len(record['search_iterations'])} iterations</summary>"
            + "".join(
                "<h4>Iteration "
                f"{iteration['iteration']} (rank {iteration['rank']})</h4>"
                f"<p>Parameters: {html.escape(str(iteration['parameters']))}</p>"
                f"<table>{self._table(iteration['validation_metrics'])}</table>"
                for iteration in record["search_iterations"]
            )
            + "</details>"
            for name, record in training["records"].items()
        )
        document = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>{html.escape(application_name)} — Model Report</title><style>
body{{font:15px Arial;margin:2rem auto;max-width:1200px;color:#172033}}
h1,h2{{color:#153b66}}table{{border-collapse:collapse;width:100%}}
th,td{{padding:.55rem;border:1px solid #ccd3dd;text-align:left}}
.plots{{display:grid;grid-template-columns:repeat(2,1fr);gap:1rem}}
img{{width:100%}}.status{{font-size:1.3rem;font-weight:bold}}
</style></head><body>
<h1>{html.escape(application_name)}</h1>
<p>Model Development, Governance and Validation Report</p>
<h2>Executive Summary</h2>
<p>Winner: <strong>{html.escape(context["winner"])}</strong>.
Governance decision: <strong>{governance["status"]}</strong>.</p>
<p>Deployment recommendation:
<strong>{context["deployment_recommendation"]}</strong>.</p>
<h2>Dataset Profile</h2>
<table>{self._table({
    "Rows": profile["rows"], "Columns": profile["columns"],
    "Target": profile["target"],
    "Memory MB": round(profile["memory_usage_mb"], 2),
    "Missing columns": len(profile["missing_columns"]),
    "Duplicates": profile["duplicate_rows"],
    "Class balance": profile["class_balance"],
})}</table>
<h2>Strategy Decisions</h2><ul>{reasoning}</ul>
<h2>Feature Engineering</h2><table>{decisions}</table>
<p>Dropped: {html.escape(", ".join(feature["dropped_columns"]) or "None")}</p>
<h2>Models Trained</h2><table><tr><th>Model</th><th>Training Rows</th><th>Time</th>
<th>Best CV</th><th>Iterations</th><th>Train AUC</th><th>Test AUC</th>
<th>Best Parameters</th></tr>{model_rows}</table>
<h2>All Grid Iteration Metrics</h2>{iteration_sections}
<h2>Winner and Validation Pack</h2><table>{metrics}</table>
<h2>Explainability</h2>
<p>Status: {explainability["status"]}. Top features:
{html.escape(", ".join(x["feature"] for x in explainability["top_features"][:10]))}</p>
<h2>Out-of-Time Vintage Validation</h2>
<table><tr><th>Vintage</th><th>Status</th><th>Rows</th><th>Score PSI</th>
<th>ROC AUC</th><th>Error</th></tr>{vintage_rows}</table>
<h2>Plots</h2><div class="plots">{images}</div>
</body></html>"""
        path = self.reports_dir / "Model_Report.html"
        path.write_text(document, encoding="utf-8")
        return {"path": str(path), "sections": [
            "Executive Summary", "Dataset Profile", "Strategy Decisions",
            "Feature Engineering", "Models Trained", "Metrics", "Plots",
            "Winner", "Deployment Recommendation",
        ]}
