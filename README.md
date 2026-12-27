# 📊 PlotPilot – AI-Powered Data Analytics

**Ask questions. Explore data. Discover insights.**

PlotPilot is an AI-powered analytics platform that transforms natural-language questions into SQL queries, interactive visualizations, and actionable insights using Google Gemini and Retrieval-Augmented Generation (RAG).

## ✨ Features

- Upload and analyze CSV and Excel datasets.
- Ask questions in plain English.
- RAG-based knowledge retrieval using Gemini embeddings.
- Automatic SQL generation using Gemini AI.
- Execute queries with DuckDB.
- Generate interactive charts using Plotly.
- Get AI-powered business insights.
- Export analysis results as CSV.

## 🛠️ Tech Stack

Python · Streamlit · Google Gemini · RAG · DuckDB · Pandas · NumPy · Plotly

## ⚙️ Getting Started

**1. Install dependencies**

```bash
pip install -r requirements.txt
```

**2. Configure your `.env` file**

```env
GEMINI_API_KEY=your_api_key
GEMINI_MODEL=gemini-2.5-flash
GEMINI_EMBEDDING_MODEL=gemini-embedding-001
GEMINI_EMBEDDING_DIMENSIONS=768
```

Get your API key from [Google AI Studio](https://aistudio.google.com/apikey).

**3. Run the application**

```bash
streamlit run app.py
```

## 🧠 How It Works

1. Upload a dataset.
2. Build the RAG knowledge base.
3. Ask questions in natural language.
4. Gemini retrieves relevant context and generates SQL.
5. DuckDB executes the query.
6. PlotPilot displays visualizations and AI-generated insights.

## 🔮 Future Scope

- Persistent vector database.
- Multi-dataset analytics.
- Advanced conversational analytics.
- Automated dashboards.

---

**PlotPilot | Turning Data into Decisions with AI.**
