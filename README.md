<<<<<<< HEAD
# Rag-med-chatbot
Medbot is a stream lit-based Retreival-Augmented-Generation (RAG) chatbot for medical pdf documents.
=======

MedBot — README

MedBot is a Streamlit-based Retrieval-Augmented-Generation (RAG) chatbot for medical PDF documents. Users upload medical PDFs, 
the app extracts and chunks text, builds vector embeddings, and exposes two retrievers (similarity & MMR) via LangChain RetrievalQA 
pipelines and a ReAct agent. The system enforces a strict safety prompt so the agent only answers from uploaded documents and always cites sources.

Features:
- Upload PDFs via Streamlit UI.
- Extract text using PyMuPDF (fitz) and chunk for retrieval.
- FAISS vector store with OpenAI embeddings.
- Two retrievers: similarity and MMR.
- RetrievalQA pipelines using ChatOpenAI and QA prompt.
- Tools wrapped into a LangChain ReAct agent with memory.
- Display trace, sources, and conversation history.

Quickstart:
1. Install dependencies.
2. Add API key via Streamlit secrets.
3. Run: streamlit run app_medbot.py

Architecture:
- PDF Upload → Extraction → Chunking → Embeddings → FAISS Vector Store → Similarity/MMR Retrievers → LangChain Agent → Output

Setup

1. Clone or unzip this folder.
   MedicalChatbot/
├── .streamlit/
│   └── secrets.toml
├── app_medbot.py
├── requirements.txt
└── README.txt

2. Create a fresh virtual environment: 
   In VS code project folder, 
   Open Terminal and execute conda commands if conda already installed.

   conda create -p venv python==3.12
   conda activate venv/

3. Create Streamlit secrets for your OpenAI key:
   mkdir .streamlit
   echo 'OPENAI_API_KEY = "sk-..."' > .streamlit/secrets.toml

4. #On Terminal execute to install all dependencies
   pip install -r requirements.txt

5. Running app 
   In VS code app Terminal run below command
 streamlit run app_medbot.py
 Opens the URL shown (e.g. http://localhost:8501) in your browser.
>>>>>>> 5127c4d (First commit)
