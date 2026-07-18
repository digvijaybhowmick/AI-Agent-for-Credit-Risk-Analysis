# Contributing

Thank you for helping improve the Autonomous Credit Risk Modeling Framework.

## Development workflow

1. Fork or clone the repository and create a focused feature branch.
2. Create a Python 3.9–3.12 virtual environment.
3. Install development dependencies:

   ```bash
   python -m pip install -r requirements-dev.txt
   ```

4. Make a small, reviewable change. Preserve the structured dictionary
   contract between agents.
5. Add or update tests for every affected agent and failure mode.
6. Run the local quality gate:

   ```bash
   ruff check .
   python -m coverage run -m unittest discover -s tests -v
   python -m coverage report
   python -m compileall -q main.py streamlit_app.py app demo tests
   ```

7. Update documentation and the changelog when behavior changes.
8. Open a pull request using the repository template.

## Engineering standards

- Never commit real customer or personally identifiable information.
- Do not silently weaken governance thresholds or validation checks.
- Keep model defaults in `config/model_rules.yaml`, not scattered in code.
- Keep application/logging settings in `config/app.yaml`.
- Return structured, JSON-serializable agent outputs where practical.
- Make errors actionable and avoid swallowing exceptions without recording why.
- Keep generated models, reports, plots, and logs out of source control.

## Commit and pull-request scope

Use imperative commit subjects such as `Add calibration drift check`. A pull
request should solve one coherent problem and explain its validation evidence.

By contributing, you agree that your contribution is licensed under the MIT
License.
