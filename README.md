# ResearchGPT – AI-Powered Academic Research Assistant

ResearchGPT is an AI-powered academic research assistant designed to help users discover research papers, explore academic literature, and obtain answers to research questions using relevant research publications.

Users can select a research topic, discover relevant academic papers, and ask questions. ResearchGPT retrieves relevant information from its indexed research collection and uses Google Gemini to generate answers with supporting sources.

## Application Screenshots

### ResearchGPT – Main Interface

![ResearchGPT Main Interface](docs/op.png)

### Research Paper Discovery and Search

![ResearchGPT Paper Discovery](docs/op2.png)

### AI-Generated Research Answers

![ResearchGPT AI Answer](docs/op3.png)

## Key Features

- **Research Topic Selection:** Explore different research areas, including Object Detection, Computer Vision, Robotics, Large Language Models, Medical Imaging, and Natural Language Processing.
- **Academic Paper Discovery:** Retrieve relevant research publications using the arXiv API.
- **PDF Processing:** Extract research paper content using PyMuPDF.
- **Semantic Search:** Convert paper content into embeddings using Sentence Transformers.
- **Vector Search:** Use FAISS for efficient similarity-based retrieval.
- **Hybrid Retrieval:** Combine semantic and keyword-based search to improve relevant paper retrieval.
- **AI-Powered Question Answering:** Generate research answers using Google Gemini.
- **Source-Based Responses:** Provide supporting research sources for generated answers.

## Technology Stack

| Component | Technologies |
|---|---|
| Frontend | React 19, Vite 8 |
| UI Libraries | Lucide React, React Markdown |
| Backend | Python, FastAPI, Uvicorn |
| Paper Discovery | arXiv API |
| PDF Extraction | PyMuPDF |
| Embeddings | Sentence Transformers |
| Vector Database | FAISS |
| Keyword Retrieval | BM25 |
| Generative AI | Google Gemini API |
| AI Model | gemini-flash-lite-latest |

## System Architecture

```text
User
 |
 v
React Frontend
 |
 v
FastAPI Backend
 |
 v
Research Paper Discovery
(arXiv API)
 |
 v
PDF Download and Extraction
 |
 v
Text Chunking and Embeddings
 |
 v
FAISS + Keyword Search
 |
 v
Relevant Research Passages
 |
 v
Google Gemini API
 |
 v
Research Answer with Sources
```

## How It Works

1. The user selects a research topic and enters a research question.
2. ResearchGPT discovers relevant academic papers from arXiv.
3. Research paper PDFs are downloaded and their text is extracted.
4. Extracted content is divided into smaller text chunks.
5. Sentence Transformers generates vector embeddings.
6. FAISS and keyword-based retrieval identify relevant passages.
7. Relevant research content is provided to Google Gemini.
8. Gemini generates an answer grounded in the retrieved research content, with supporting sources.

## Project Structure

```text
ResearchGPT/
│
├── app/
│   ├── __init__.py
│   ├── api.py
│   ├── check_papers.py
│   ├── embeddings.py
│   ├── llm.py
│   ├── paper_fetcher.py
│   └── search.py
│
├── frontend/
│   ├── public/
│   ├── src/
│   │   ├── assets/
│   │   ├── App.jsx
│   │   ├── App.css
│   │   ├── index.css
│   │   └── main.jsx
│   ├── package.json
│   └── vite.config.js
│
├── docs/
│   ├── op.png
│   ├── op2.png
│   └── op3.png
│
├── requirements.txt
└── README.md
```

## Installation and Setup

### Prerequisites

- Python 3.10 or later
- Node.js and npm
- Git
- Google Gemini API key

### 1. Clone the Repository

```bash
git clone https://github.com/Vignesh-2424/ResearchGPT.git
cd ResearchGPT
```

### 2. Set Up the Python Backend

Create and activate a virtual environment:

```bash
python -m venv venv
```

Windows:

```bash
venv\Scripts\activate
```

Install Python dependencies:

```bash
pip install -r requirements.txt
```

### 3. Configure Environment Variables

Create a `.env` file in the main project directory and add:

```env
GEMINI_API_KEY=your_gemini_api_key
```

Never upload your actual API key to GitHub.

### 4. Start the Backend

```bash
uvicorn app.api:app --reload
```

The backend will be available at:

```text
http://localhost:8000
```

### 5. Start the Frontend

Open another terminal:

```bash
cd frontend
npm install
npm run dev
```

Open the local website shown by Vite, usually:

```text
http://localhost:5173
```

## API Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | Backend welcome/status |
| POST | `/api/discover` | Research paper discovery |
| POST | `/api/ask` | Research question answering |
| GET | `/api/topics` | Available research topics |

Interactive API documentation is available at:

```text
http://localhost:8000/docs
```

## Environment Variables

| Variable | Description |
|---|---|
| `GEMINI_API_KEY` | Google Gemini API authentication key |

## Future Improvements

- Integration with additional academic paper sources.
- Improved research paper ranking and retrieval.
- More detailed research paper analysis.
- Better research gap identification.
- Expanded literature review assistance.
- Improved scalability and paper collection management.

## 🚀 Live Demo

**Try ResearchGPT here:** [https://research-gpt-lac.vercel.app/](https://research-gpt-lac.vercel.app/)

Explore ResearchGPT, an AI-powered research assistant that discovers academic papers and answers research questions using Google Gemini.

## Author

**R. S. Vignesh**

AI and Machine Learning | ResearchGPT

GitHub: https://github.com/Vignesh-2424

---

*ResearchGPT – Making academic research discovery and exploration easier with AI.*