## Files in this zip

  eda_llm_questions.py      Original EDA script (unchanged)
  semantic_validation.py    Semantic analysis + ground truth validation (Ollama)
  dashboard.py              Streamlit interactive dashboard (7 tabs)
  requirements.txt          All dependencies


## Setup

  pip install -r requirements.txt


## Ollama Setup (required for Step 2 — LLM validation)

  1. Download and install Ollama from https://ollama.com/download
     (It installs an `ollama` CLI and a background service.)

  2. Pull the model you want to use:
       ollama pull llama3.2

  3. Start the Ollama server (keep this terminal open while running Step 2):
       ollama serve

  The server listens on http://localhost:11434 by default.
  No API key is required — everything runs locally.

  To change the model, open semantic_validation.py and edit line:
       OLLAMA_MODEL = "qwen2.5-math:7b"
  Any model you have pulled (e.g. "mistral", "phi3") will work.


## Run order  (important — each step feeds the next)

  Step 1:  python eda_llm_questions.py
           Creates: eda_outputs/processed_questions.csv

  Step 2:  python semantic_validation.py
           (Ollama must be running — see Ollama Setup above)
           Opens:   eda_outputs/processed_questions.csv
           Creates: semantic_similarity_pairs.csv
                    validation_results.csv
                    validation_wrong_answers.csv
                    processed_questions_enriched.csv
                    charts 15 - 19

  Step 3:  streamlit run dashboard.py
           Opens:   http://localhost:8501


## Dashboard tabs

  1. Distributions      Word count, violin, boxplots, answer format
  2. Categories         Template, topic, MCQ options, hint count, top answers
  3. NLP & N-Grams      TTR table, unigram/bigram/trigram, prompt violin
  4. TF-IDF Similarity  Live threshold slider, heatmap, near-dup pairs
  5. Semantic Analysis  Sentence-embedding heatmap, dup rate, pairs table
  6. Validation         Accuracy by source/template, fuzzy scores, wrong answers
  7. Data Explorer      Search, filter, download CSV

  The dashboard works after Step 1 alone.
  Tabs "Semantic" and "Validation" activate automatically once Step 2 is complete.


## Folder structure after all steps

  EDA_analysis/
  ├── eda_llm_questions.py
  ├── semantic_validation.py
  ├── dashboard.py
  ├── requirements.txt
  ├── README.txt
  └── eda_outputs/
      ├── processed_questions.csv           (step 1)
      ├── processed_questions_enriched.csv  (step 2)
      ├── semantic_similarity_pairs.csv     (step 2)
      ├── validation_results.csv            (step 2)
      ├── validation_wrong_answers.csv      (step 2)
      └── charts 01-19 (.png)


## Troubleshooting

  "ollama is not recognized" in PowerShell
    → Restart PowerShell / your terminal after installing Ollama.
      The installer adds Ollama to PATH but the current session won't see it yet.

  "Cannot reach Ollama" error in Step 2
    → Make sure `ollama serve` is running in a separate terminal.

  Step 2 is slow
    → This is normal — 641 LLM calls are made locally.
      Speed depends on your hardware (GPU recommended for llama3.2).
      Use a smaller/faster model like "phi3" if needed:
        ollama pull phi3
      Then set OLLAMA_MODEL = "phi3" in semantic_validation.py.
