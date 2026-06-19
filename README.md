# Parallel Review Analyzer using LangChain & Gemini

A Python application that leverages LangChain LCEL (LangChain Expression Language) and Google's `gemini-2.5-flash` model to analyze product reviews. It processes multiple extraction tasks concurrently (Parallel Execution) and outputs strongly-typed structured JSON data.

## 🚀 Key Features

- **Parallel Execution:** Uses LangChain's `RunnableParallel` to execute feature extraction and sentiment analysis pipelines concurrently, reducing API latency
- **Structured Outputs:** Uses Pydantic and `JsonOutputParser` to guarantee that the LLM's response strictly adheres to a predefined JSON schema
- **Gemini-Powered:** Integrated with Google's fast and highly efficient `gemini-2.5-flash` model
- **Type Safety:** Full type hints and Pydantic models for robust data validation
- **Clean Architecture:** Modular design with separate prompt templates, parsers, and chains

## 🛠️ System Architecture

The project splits a single input review into two branches, processes them concurrently through Gemini via individual prompts, and merges the responses into a structured output dictionary:

## 📦 Prerequisites

- Python 3.8 or higher
- Google Gemini API key

## 🔧 Installation

1. Clone the repository:
```bash
git clone https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git
cd YOUR_REPO_NAME

pip install langchain-core langchain-google-genai pydantic

Usage:
Run the main script to process the sample review text:

bash
python practice.py
Sample output
--- Features Extracted ---
{
  "feature": ["battery", "sound", "comfort", "price", "connectivity"]
}

--- Sentiment Analysis ---
{
  "sentiment": "positive",
  "score": 8,
  "keyPhrases": "amazing battery life, crystal clear sound, tight ear cushions, bluetooth pairing attempts"
}
