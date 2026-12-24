# SafeSignal AI

Local simulation for fictional traffic reports. No dispatch, messaging or downstream action. Approval records an operator's decision in SQLite only. Operator names are self-reported. There is no authentication, encryption at rest, retention policy or tamper-resistant audit store. Keep the services on loopback and use fictional data.

## Run

On the prepared Windows machine use `python run.py`. For a fresh environment (tested with Python 3.14 on Windows) run from this directory in PowerShell.

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python sources.py
.venv\Scripts\python train.py
.venv\Scripts\python run.py
```

Open [Streamlit](http://127.0.0.1:8501) or [FastAPI docs](http://127.0.0.1:8765/docs). Ctrl+C stops the launcher. The prepared machine has FastAPI in .deps, which run.py loads outside virtual environments. To test outside a virtual environment set `$env:PYTHONPATH=".deps"` first. Run `python -m pytest -q` and `python train.py` using the selected interpreter.

## Review flow

Enter initials, choose **Use sample report**, then **Analyze report**. Check the original text against the suggestions. Edit category, severity, location and checklist. A category change requires redrafting. Confirm review and approve or reject the combined result. Use history to find pending work and view decisions. Rejection preserves the reviewed fields as a rejected proposal. Decisions are final within this demo.

* POST /incidents/predict accepts actor and report, saves a pending record and returns its ID and prediction.
* POST /incidents/{id}/checklist accepts actor and optional category query parameter. Each regeneration issues a new draft token.
* POST /incidents accepts incident_id, draft_token (the draft's created_token), actor, category, severity, location, steps, decision and optional notes. Stale drafts and repeat decisions return 409.
* GET /incidents supports q, category, severity, status and offset with 50 records per page. GET /incidents/{id} includes original predictions, current draft, decision and event summary. GET /health returns model and playbook metadata.
* SAFESIGNAL_DB defaults to incidents.sqlite. Audit events retain every draft and decision with UTC timestamps. Unsaved UI edits are transient.

## Training and evaluation

Both scikit-learn models load from traffic.joblib. The prepared workspace includes training extracts and fitted models. The download step is needed only for a fresh checkout without cached data. Restart the app after retraining. Keep use to noncommercial research.

Run `python train.py` to fit the base models and both Medium/High classifiers. Training uses the extended extracts installed by `python sources.py`. Run `python check_impact.py` for the reserved and supplemental comparisons. [Prior results](evaluation_v4.json) preserve the v4 benchmark.

The severity model checks Critical first using thresholds based on closure wording and disruption cues. Two additional classifiers must agree to switch a Medium or High decision. Low and Critical decisions remain fixed. The displayed score is the uncalibrated base model score for the final label.

See [evaluation and data sources](EVALUATION.md) for held-out scores, label definitions, sampling, error counts and limitations. Crash severity measures traffic disruption. Injury risk and non-crash severity require independent review. Confidence scores are uncalibrated. Previously saved predictions retain their original version.

## Playbook and optional GPTastra adapter

playbook.json contains unapproved review prompts only. PLAYBOOK can point to a replacement JSON file with the same structure. Set approved to true only after organizational approval, and change version whenever content changes. The flag is a declaration, with no independent verification.

By default drafting uses all local steps. No provider contract was available. api.py assumes an HTTPS chat-completions endpoint with bearer authentication, JSON mode and choices[0].message.content. Only configure GPTASTRA_URL (full endpoint), GPTASTRA_KEY and GPTASTRA_MODEL together after verifying compatibility and authorization to transmit the full report, extracted fields, category and optional steps. Setting all three enables external calls on drafting. The adapter accepts exact report excerpts and valid optional step indices only. Required and category-specific steps always come from the local file. Invalid selections or provider failures fall back to the local draft. Human edits are stored separately. Provider behavior was tested with mocked responses only.
