# Clerk Desk - Petition Triage Engine for Citizen Grievances
HackNorth Polar Edition, problem 1.3. Classifies each petition into a department, gives an urgency label with a
reason, a one-line summary and any earlier repeat complaints. Includes a heat map of hotspots and three role views
(Clerk, Department supervisor, Citizen).

## Run
```bash
pip install -r requirements.txt
python -m data.generate_data     # seeded synthetic data: data/petitions.csv + data/challenge_set.csv
python train.py                  # models/triage.joblib
python evaluate.py               # reports/*  and  models/dup_config.json
streamlit run app.py
```
If you see a scikit-learn pickle error, run `python train.py` again (the app also retrains automatically when the saved model cannot be loaded).

Optional: `python -m triage.finetune_transformer` (IndicBERT fine-tune, needs internet + GPU/CPU time), then re-run `evaluate.py`.

## Layout and ownership
| Path | Agent | What it does |
|---|---|---|
| `schemas/schema.py` | shared | The data contract: columns, departments, urgency levels, areas |
| `data/` | 1 - Data | Template bank (EN/TA/HI/TE/Tanglish), seeded generator, hand-written challenge set |
| `triage/classifier.py`, `triage/lang.py`, `train.py`, `triage/finetune_transformer.py` | 2 - Classifiers | TF-IDF + LR for department and urgency, reasons from top-weighted words, summaries, language detection |
| `triage/duplicates.py`, `evaluate.py` | 3 - Duplicates + errors | multilingual-e5 (or offline TF-IDF fallback), location-gated repeat detection, metrics, failure gallery |
| `triage/hotspots.py`, `app.py` | 4 - Demo app | Heat map (grid and map), sortable cluster table, role views |

## Design decisions worth saying out loud
- **Split by cluster**, so a repeat complaint never sits in both train and test.
- **Challenge set**: 17 hand-written petitions not derived from the templates, reported separately from the synthetic test set. Synthetic test accuracy flatters the model; the challenge set does not.
- **Ambiguous issues by design** (`amb*`: sewage in drinking water, garbage breeding mosquitoes, dark streets and safety, open sewer trench on a road) feed the error analysis.
- **Repeat detection is location-gated**: two petitions are repeats only if they are about the same area and are textually similar.
- **Reasons are explainable**: the "signals" are the words that pushed the urgency model toward its label.

## Known limitations (state these to the judges)
- Data is synthetic and template-based, so low-resource languages (TA/HI/TE) have few phrasings and score lower.
- The offline fallback for duplicates cannot match across languages. With `sentence-transformers` installed, `evaluate.py` switches to multilingual-e5 automatically and re-tunes the threshold; check `recall_cross_language` in `reports/metrics.json`.
- Area detection reads Latin-script area names only; citizens can pick the area from a dropdown.
- No translation, voice petitions or real SMS are implemented. The SMS preview is a mock.
- `finetune_transformer.py` was not run in the development sandbox (no Hugging Face access).
- Clusters use single-linkage on similarity, so one bridging petition can merge two clusters.

## Credits and licences
scikit-learn (BSD-3), pandas (BSD-3), Streamlit (Apache-2.0), Plotly (MIT), pydeck (MIT), sentence-transformers (Apache-2.0),
`intfloat/multilingual-e5-small` and AI4Bharat IndicBERT (check each model card for the current licence before submission).
The seeded petition data (`data/petitions.csv`) is synthetic and contains no personal information.

## Petition registration and storage
Petitions submitted through the Clerk ("Live triage") or Citizen ("Submit a petition") forms need Full Name, Mobile Number (10-digit Indian number),
Locality and Description of the Problem. They are saved to a SQLite database (`data/hacknorth.db`, created automatically; override the
location with the `HACKNORTH_DB` environment variable) by `triage/petition_store.py`. The CSV stays read-only seed data; the "Total petitions"
count is the CSV rows plus the rows in the database. Petition IDs are `N0001`, `N0002`... and are never reused. **The database holds
personal details: keep it out of version control (it is in `.gitignore`), and names and mobile numbers are never shown in the app.**
The heat-map Map view uses Esri World Imagery tiles (attribution is shown on the map); review Esri's terms before any production use.
