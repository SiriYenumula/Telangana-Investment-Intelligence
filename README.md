# Telangana Investment Intelligence

An AI-powered Retrieval-Augmented Generation (RAG) application that helps users explore and ask questions about the **Invest Telangana Global Summit 2026 Report**.

## Project Overview

Telangana Investment Intelligence uses Large Language Models (LLMs) and hybrid document retrieval to provide answers based on information contained in the uploaded investment report.

The application combines semantic vector search and keyword-based retrieval to find relevant document content before generating answers using Google Gemini.

## Key Technologies

- **Programming Language:** Python
- **LLM:** Google Gemini
- **Framework:** LangChain
- **Vector Database:** ChromaDB
- **Retrieval:** BM25 and Hybrid Retrieval
- **PDF Processing:** PyPDF
- **Web Application:** Streamlit

## Project Structure

```text
Telangana-Investment-Intelligence/
│
├── data/
│   └── Invest Telangana Global Summit 2026 Report.pdf
│
├── src/
│   ├── ingestion.py
│   ├── retrieval.py
│   └── llm.py
│
├── app.py
├── config.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Features

- PDF document ingestion
- Document chunking and processing
- Vector-based document retrieval
- BM25 keyword-based retrieval
- Hybrid retrieval
- Gemini-powered answer generation
- Streamlit user interface

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/SiriYenumula/Telangana-Investment-Intelligence.git
cd Telangana-Investment-Intelligence
```

### 2. Create a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file in the project root and add your Google API key:

```env
GOOGLE_API_KEY=your_google_api_key
```

Never upload your API key or `.env` file to GitHub.

### 5. Run the application

```bash
streamlit run app.py
```

## Project Objective

To make investment-related information from the Telangana Global Summit report easier to access through an AI-powered question-answering system.

## Developer

**Siri Yenumula**

GitHub: [SiriYenumula](https://github.com/SiriYenumula)

---

*Built using Python, LangChain, Google Gemini, ChromaDB, and Streamlit.*
