# CPSC 254 — Assignment 4

## Overview
This project implements four components for CPSC 254 Applied Artificial Intelligence:

1. **Text classification:** Train and compare MLP classifiers on the AG News dataset using CountVectorizer and TF-IDF.
2. **LLM classification agent:** Classify news articles with a LangChain agent using the Nautilus `gpt-oss` model and compare its predictions with the Part 1 classifier.
3. **Retrieval-Augmented Generation (RAG):** Answer questions grounded in the CPSC 254 syllabus using ChromaDB and Nautilus `gpt-oss`.
4. **Speech recognition and synthesis:** Transcribe spoken syllabus questions and speak RAG-generated answers.

## Environment requirements
- Python 3.12 recommended
- Windows PowerShell for the commands below (other operating systems require different activation commands)
- Internet connection for AG News dataset access, Nautilus requests, and Google speech recognition
- A valid Nautilus API key
- Microphone for live speech-to-text and speakers for text-to-speech (an audio-file input option is also available for STT)

## Installation
Open a terminal in the `Assignment4` project directory.

### 1. Create and activate a virtual environment
```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 2. Install dependencies
Install the provided requirements for Parts 3 and 4:
```powershell
python -m pip install -r requirements-part3.txt
python -m pip install -r requirements-part4.txt
```

Part 1 also requires the following packages:
```powershell
python -m pip install scikit-learn pandas numpy joblib datasets
```

**Part 2:** Install any additional LangChain dependencies specified by the teammate's final, working `classification_agent.py`. For a LangChain-based agent using Nautilus, these commonly include `langchain` and `langchain-openai`, but confirm the actual imports and run instructions before final submission.

The Part 1 program attempts `torchtext` first and falls back to Hugging Face `datasets` when `torchtext` is unavailable. Installing `torchtext` is therefore not required for the fallback workflow.

## Nautilus configuration
Create a `.env` file in the project root:

```dotenv
OPENAI_API_KEY=your_nautilus_api_key
OPENAI_BASE_URL=https://ellm.nrp-nautilus.io/v1
```

Replace the placeholder with your own key. **Never commit or submit `.env`, API keys, or passwords.** The `.gitignore` excludes `.env`, `.venv/`, Python cache files, and `chroma_db/`.

## Run the programs
Run commands from the project root with the virtual environment activated.

### Part 1 — Traditional text classification
```powershell
python topic_classifier.py
```
Loads AG News, trains four MLP configurations, displays metrics and confusion matrices, and writes `artifacts/best_model.joblib` and `artifacts/part1_summary.csv`. Training may take time.

### Part 2 — LLM classification agent
```powershell
python classification_agent.py
```
**Verify this command against the teammate's final implementation.** The final agent should implement the required news classification and 200-example comparison. The saved Part 1 model is needed for that comparison.

### Part 3 — Syllabus RAG
Place `CPSC 254_SYL.pdf` in the project root, then run:
```powershell
python rag.py
```
Enter a syllabus question, or type `exit` to quit. The program creates the persistent Chroma database on its first run and reuses it when the PDF and indexing settings have not changed.

To evaluate the three syllabus questions:
```powershell
python rag_eval.py
```
This writes `rag_eval_results.json`. **Important:** The evaluation script writes placeholder ratings each time it runs; review the generated answers and fill in the accuracy, completeness, relevance, justification, and unsupported-claims fields afterward. Rerunning the script will overwrite manual edits.

### Part 4 — Speech-to-text and text-to-speech
For a microphone-recorded question (seven seconds by default):
```powershell
python stt_rag.py
```

For a prerecorded WAV, AIFF, or FLAC question:
```powershell
python stt_rag.py --audio question.wav
```

For spoken playback of a RAG answer:
```powershell
python tts_rag.py
```

To save a spoken answer as a WAV file on Windows:
```powershell
python tts_rag.py --question "Does CPSC 254 have a final exam?" --save spoken_answer.wav
```

The STT program uses `SpeechRecognition` with Google's speech-recognition service. The TTS program uses `pyttsx3` and requires working audio output.

## Project files and generated outputs
- **Python source:** `topic_classifier.py`, `classification_agent.py`, `rag.py`, `rag_eval.py`, `stt_rag.py`, `tts_rag.py`
- **Input document:** `CPSC 254_SYL.pdf`
- **Part 1 results:** `artifacts/best_model.joblib`, `artifacts/part1_summary.csv`
- **RAG configuration and evaluation:** `rag_index_config.json`, `rag_eval_results.json`
- **Dependencies:** `requirements-part3.txt`, `requirements-part4.txt` (plus the documented Part 1 and confirmed Part 2 packages)
- **Generated locally:** `chroma_db/`, `.venv/`, `__pycache__/` (not committed)

## Notes and limitations
- Use only the official AG News train/test splits for the classification experiments.
- The RAG answers are restricted to retrieved syllabus excerpts; questions outside the syllabus should receive an insufficient-information response.
- Initial RAG indexing may download Chroma's local embedding model.
- Speech recognition can be affected by microphone quality, pronunciation, and background noise and requires internet access.
- The class report contains results, screenshots, evaluation ratings, and links to speech demonstrations.
