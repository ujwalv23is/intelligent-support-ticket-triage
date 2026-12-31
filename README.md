# Support ticket triage and analytics

A Python and Streamlit app that helps a support agent route English customer requests to 10 departments. A Linear SVM suggests a department, rules assign priority, and the person reviewing the ticket decides where it goes.

## Streamlit Community Cloud

[Set up a Cloud deployment](https://share.streamlit.io/deploy?repository=ujwalv23is%2Fintelligent-support-ticket-triage&branch=main&mainModule=demo.py) using branch `main`, entry point `demo.py` and Python 3.13. Use fictional data only. Each browser session gets its own temporary ticket files and Excel download. A new session starts empty. The local entry point `dashboard.py` instead uses persistent files in the project folder.

## Try it locally

Use Python 3.13 (tested with 3.13.7). Run these commands in PowerShell from the project folder. The included model and evaluation results let you start without downloading the training dataset.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run dashboard.py --server.address 127.0.0.1
```

Open [the local dashboard](http://127.0.0.1:8501) or use the URL printed by Streamlit. Only load trusted Joblib files. Loading a file can execute Python code.

1. Under **New ticket**, enter a request such as "I need a copy of my invoice."
2. Choose **Review ticket**. Check the suggested department and priority. Change the department if needed, then save.
3. Search by description or exact ID. Use **Update status** to move a ticket through Open, In Progress, Resolved and Closed.
4. Open **Model Performance** to compare evaluation results with live feedback.

For a terminal-only session, run `python triage.py` with the same environment active.

## How routing works

- **Department suggestion.** The saved pipeline converts single words and adjacent word pairs into TF-IDF features. A linear support vector machine selects one department. If the model is unavailable or no features match, the app identifies the suggestion as a keyword fallback.
- **Priority.** Rules look for urgency, blocked work and lower-priority requests. The default is Medium.
- **Duplicate review.** The app compares normalized wording against Open and In Progress tickets. A similarity score of at least 80% prompts a review. Separate requests can still be saved.
- **Feedback.** Each review records the predicted and final departments, prediction source and whether the suggestion changed. The correction rate counts changes among reviewed Linear SVM suggestions. It excludes sample, fallback and unknown predictions. Accepting a prediction does not prove it was correct. Feedback does not retrain the model automatically.

## Evaluation

Both rows below use the same 3,263 English tickets from the fifth fold. Training used the first three folds to compare settings on the fourth. The selected configuration was then fitted on folds one through four for this comparison.

| Linear SVM | Accuracy | Macro F1 |
| --- | ---: | ---: |
| Original | 52.38% | 50.66% |
| Tuned | 69.08% | 70.41% |

The tuned model uses unigrams and bigrams, a minimum document frequency of 3, sublinear term frequency, C = 2 and square-root inverse-frequency weighting. Macro F1 gives every department equal weight. The largest confusion was 104 Product Support tickets routed to Technical Support.

These are internal benchmark results. The original model comparison used all five folds, so this is not an independent external test. The saved model was refitted on all 16,317 prepared tickets. Check suggestions before routing real requests.

[Validation runs](tuned_model/validation.csv) · [Department metrics](tuned_model/categories.csv) · [Confusion matrix](tuned_model/confusion_matrix.csv)

## Which files are required?

| Files | Role |
| --- | --- |
| `dashboard.py`, `triage.py`, `duplicates.py`, `routing.py`, `excel_export.py`, `performance.py` | Application code for the full dashboard |
| `demo.py` | Session-specific storage for the public Streamlit demo |
| `requirements.txt` | Dependencies for running the dashboard and tests |
| `requirements-training.txt` | Additional dependencies for retraining with Python 3.13 |
| `tuned_model/routing.npz` | Vocabulary, TF-IDF weights and Linear SVM coefficients for NumPy inference |
| `tuned_model/routing_candidate.joblib` | Original fitted scikit-learn pipeline for training and verification |
| `tuned_model/predictions.csv` | Historical performance tab. Live tickets work without it |
| `tickets.csv`, `tickets.xlsx` | Local records and Excel export, created on first save. Back up the CSV before moving computers |
| `test_support.py` | Automated tests using temporary ticket files |
| `prepare_tobi.py`, `train_routing.py`, `tune_routing.py` | Rebuild the training data, compare models and tune the SVM |
| `tobi_support_source.csv`, `tobi_english_candidates.csv` | Local source and cleaned training data. Excluded from Git |
| `model_comparison/predictions.csv` | Intermediate predictions required by the tuning script. Recreated by training |
| `model_comparison/routing_model.joblib` | Original comparison winner. Optional after training |
| Other CSV files in `model_comparison/` and `tuned_model/` | Optional experiment reports |
| `TOBI_SOURCE.md`, `README.md`, `.gitignore` | Attribution, usage instructions and Git exclusions |

The local VS Code settings and generated modernization hooks are unrelated to running the app. Git ignores those files and Python caches.

## Run the tests

```powershell
.\.venv\Scripts\python.exe -m unittest -v
```

Tests cover priority, duplicate checks, ML and fallback routing, legacy CSV formats, Excel export, feedback, status changes and dashboard interactions. The model and evaluation files must be present for the full suite.

## Reproduce training (optional)

The [Tobi-Bueck customer support dataset](https://huggingface.co/datasets/Tobi-Bueck/customer-support-tickets) is published under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). See [source details and preprocessing](TOBI_SOURCE.md). This project uses English message bodies to predict the original routing queue.

Run the following from the project folder. Training overwrites generated models and reports. Skip the download if the source CSV is already present.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-training.txt
Invoke-WebRequest -Uri "https://huggingface.co/datasets/Tobi-Bueck/customer-support-tickets/resolve/main/aa_dataset-tickets-multi-lang-5-2-50-version.csv" -OutFile tobi_support_source.csv
.\.venv\Scripts\python.exe prepare_tobi.py
.\.venv\Scripts\python.exe train_routing.py
.\.venv\Scripts\python.exe tune_routing.py
```

The first script filters and deduplicates English requests. The second compares models with shared five-fold splits. The third reads the comparison predictions and selects the best validation macro F1. Restart Streamlit after replacing the model. Results can change if the upstream dataset changes.

## Storage and privacy

This is a local, single-user project. It has no separate user accounts or database locking for concurrent edits. Use synthetic tickets for public demos. Keep real ticket data private. The app stores times in India Standard Time (UTC+05:30). Excel is regenerated from CSV, so manual spreadsheet edits can be lost. If Excel locks the workbook, close it and choose **Refresh Excel file**.
