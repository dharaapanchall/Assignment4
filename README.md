# CPSC 254 Assignment 4

## Overview
This project includes AG News classification,
an LLM classification agent, syllabus-based RAG,
speech recognition, and text-to-speech.

## Requirements
- Python 3.12 recommended
- Internet connection
- Nautilus API key
- Microphone and speakers for Part 4

## Installation

Create and activate a virtual environment:

py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1

Install dependencies:

python -m pip install -r requirements.txt

## Environment Setup

Create a .env file containing:

OPENAI_API_KEY=your_nautilus_api_key
OPENAI_BASE_URL=https://ellm.nrp-nautilus.io/v1

Do not upload your actual API key.

## Running the Programs

Part 1:
python topic_classifier.py

Part 2:
python classification_agent.py

Part 3:
python rag.py
python rag_eval.py

Part 4:
python stt_rag.py
python tts_rag.py

## Notes

Place CPSC 254_SYL.pdf in the project directory.

The RAG program creates and reuses a local
Chroma vector database.

The initial run may download the local
embedding model.

Speech-to-text requires an internet connection.

Text-to-speech uses the computer's speakers.
``