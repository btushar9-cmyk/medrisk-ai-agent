# MedRisk AI Agent (Mac prototype)

A local Streamlit decision-support prototype for uploading controlled-copy PDF, DOCX, XLSX/XLS/CSV and TXT quality records. It:
- extracts text locally;
- detects candidate DFMEA/PFMEA/CAPA/risk/complaint topics;
- finds candidate cross-record links using transparent TF-IDF similarity;
- surfaces rule-based review suggestions;
- provides evidence retrieval for questions;
- records reviewer acceptance/rejection rationale in a local SQLite database.

## What it does NOT do
It does not autonomously learn, approve CAPAs, change risk files, release devices, determine regulatory compliance, or make medical/patient safety decisions. For production use, implement validation, data governance, cybersecurity controls, access management, audit trails and formal change control.

## Mac installation
1. Install Homebrew (if absent):
   ```bash
   /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
   ```
2. Install Python 3.11 or newer:
   ```bash
   brew install python@3.11
   ```
3. In Terminal, go to the folder containing this project and run:
   ```bash
   cd ~/Downloads/medrisk-ai-agent
   python3 -m venv .venv
   source .venv/bin/activate
   pip install --upgrade pip
   pip install -r requirements.txt
   streamlit run app.py
   ```
4. A browser should open at `http://localhost:8501`.
5. To stop it: press `Control + C` in Terminal.
6. To start it later:
   ```bash
   cd ~/Downloads/medrisk-ai-agent
   source .venv/bin/activate
   streamlit run app.py
   ```

## Recommended next production phases
1. Replace keyword tagging with approved data schema + mapping configuration.
2. Connect read-only exports/APIs from eQMS, complaint and PLM systems.
3. Add document OCR only after validation for scanned PDFs.
4. Use a private, validated LLM/RAG service with citations to page/row/cell, prompt/version logging and human approval.
5. Validate the intended use and model performance; establish CAPA and model-change processes.

## Standards / regulatory context
Do not copy paid ISO text into the tool unless your company has licensed it. Create a controlled internal clause-to-procedure mapping owned by Regulatory/Quality.
