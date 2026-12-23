# AI-Powered Healthcare Intelligence Network
## Run on Windows
1. Install Python 3.10+ (tick "Add to PATH").
2. Extract the ZIP, double-click `setup.bat` (needs internet once), then `run.bat`.

Manual commands:

    python -m venv .venv
    .venv\Scripts\activate
    pip install -r requirements.txt
    python training\train.py
    python -m pytest
    streamlit run home.py

No API keys needed.
## Data and limitations (say these in your viva)
- Disease and medicine files come from github.com/AbhaySingh71/AI-Powered-Healthcare-Intelligence-Network (MIT, see data/REFERENCE_LICENSE.txt; original data source not documented there).
- Disease data: 4920 rows but only 304 unique. Duplicates are removed before splitting. A perfect score shows the data is synthetic and easy, not clinical accuracy.
- Heart data: github.com/rikhuijzer/heart-disease-dataset (combined UCI-style records). Verify its licence before redistributing. Zero cholesterol/BP treated as missing.
- Medicine data has no ingredients; similarity uses use category and description only.
- MediBot retrieves passages (FAISS + TF-IDF); it does not generate text. The bundled notes are short summaries written for this demo: check them against the linked WHO pages. Add trusted PDF/TXT/MD files to data/knowledge (TXT/MD: first paragraph is the source name).
- Reports and confusion matrices: reports/model_evaluation.
