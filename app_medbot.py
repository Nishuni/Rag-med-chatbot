# app_medbot.py

# Install:
# pip install streamlit pymupdf faiss-cpu langchain langchain-community openai

import os
import streamlit as st
import fitz  # PyMuPDF
from datetime import datetime

from langchain_community.embeddings import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.chat_models import ChatOpenAI
from langchain.chains import RetrievalQA
from langchain.text_splitter import CharacterTextSplitter
from langchain.memory import ConversationBufferMemory
from langchain.agents import initialize_agent, Tool
from langchain.prompts import PromptTemplate
from langchain.prompts import SystemMessagePromptTemplate

#  Configuration & Safety
import openai
# Set your OpenAI API key here or use Streamlit secrets

#openai.api_key = "sk-proj-*****"
st.set_page_config(page_title="MedBot RAG Chatbot", layout="centered")
openai_key = st.secrets.get("OPENAI_API_KEY")

# Check if the key is available
if not openai_key:
    st.error("🔑 No OPENAI_API_KEY found in .streamlit/secrets.toml!")
    st.stop()

# This pulls openapi key from streamlit secrets
openai_api_key = openai_key
os.environ['OPENAI_API_KEY'] = openai_api_key

os.environ["KMP_DUPLICATE_LIB_OK"]="TRUE"
#  Disclaimer
DISCLAIMER = (
    "⚠️ **Disclaimer**: I am not a substitute for professional medical advice. "
    "Always consult a qualified healthcare provider."
)

#  Streamlit UI Setup

st.title("💊 MedBot: AI‑Powered Medical Assistant")
st.write(DISCLAIMER)
uploaded = st.file_uploader("📄 Upload one or more medical PDFs", type="pdf", accept_multiple_files=True)

# Persistent session state
if "history" not in st.session_state:
    st.session_state.history = []


def extract_text(files):
    text = ""
    for f in files:
        pdf = fitz.open(stream=f.read(), filetype="pdf")
        for page in pdf:
            text += page.get_text() + "\n"
    return text


if uploaded:
    st.info("🔄 Processing documents…")
    raw = extract_text(uploaded)

    #  Chunk & Embed
    splitter = CharacterTextSplitter(separator="\n", chunk_size=1000, chunk_overlap=200)
    docs = splitter.split_text(raw)
    bb = FAISS.from_texts(docs, OpenAIEmbeddings())

    #  Build RetrievalQA pipelines with citations
    llm = ChatOpenAI(temperature=0)
    retr_sim = bb.as_retriever(search_type="similarity", search_kwargs={"k": 3})
    retr_mmr = bb.as_retriever(search_type="mmr", search_kwargs={"k": 5})
    
    # Define your own prompt template
    QA_PROMPT = PromptTemplate(
    template="""
    You are a helpful medical assistant. Use the following context to answer the question, 
    and be concise. Cite sources in brackets when relevant.Use ONLY the context below to answer.
    If the answer is not in the context, say I am sorry, I am  not confident about that topic based
    on the uploaded medical documents..

    Context: {context}

    Question: {question}
    Answer:
    """,    
    input_variables=["context", "question"]
    )


    qa_sim = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=retr_sim,
        return_source_documents=True,
        chain_type="stuff",
        chain_type_kwargs={"prompt": QA_PROMPT}
    )
    qa_mmr = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=retr_mmr,
        return_source_documents=True,
        chain_type="stuff",
        chain_type_kwargs={"prompt": QA_PROMPT}
    )

    def similarity_tool_func(q: str) -> str:
        resp = qa_sim({"query": q})
        return resp["result"]

    def mmr_tool_func(q: str) -> str:
        resp = qa_mmr({"query": q})
        return resp["result"]

    tools = [
    Tool(name="SimilarityMedicalQA", func=similarity_tool_func, description="Similarity-based QA"),
    Tool(name="MMRMedicalQA",        func=mmr_tool_func,        description="MMR-based QA"),
    ]
    #  Wrap pipelines as LangChain Tools
    tools = [
        Tool(
            name="SimilarityQA",
            func=similarity_tool_func,
            description="Basic medical QA via similarity search"
        ),
        Tool(
            name="MMRQA",
            func=mmr_tool_func,
            description="In depth QA via maximal marginal relevance"
        ),
    ]

    #  Initialize ReAct agent with memory & intermediate steps
    
    if "agent" not in st.session_state:
        # 1) Create Memory once
        st.session_state.memory = ConversationBufferMemory(
            memory_key="chat_history", return_messages=True
        )

    system = SystemMessagePromptTemplate.from_template("""
        You are MedBot. You MUST use one of the provided tools (SimilarityQA or MMRQA) 
        to answer any question. If SimilarityQA tool yields no context, respond exactly:
        “I am sorry, I am  not confident about that topic based
        on the uploaded medical documents.”
        Do NOT answer from your own knowledge under any circumstances.
        Use the tools to find information only from the uploaded medical documents.
        Always cite sources in brackets like [source1, source2].""")     
    
    agent = initialize_agent(
        tools=tools,
        llm=llm,
        agent="zero-shot-react-description",
        memory=st.session_state.memory,
        verbose=True,
        return_intermediate_steps=True,
        handle_parsing_errors=True,
        agent_kwargs={"system_message": system}
    )

    st.success("✅ Documents processed — ready for questions!")

    #  Chat interface
    query = st.text_input("💬 Ask your medical question here:")
    if query:
        with st.spinner("🤖 Thinking…"):
            try:
                result = agent({"input": query})
                answer = result["output"]
                trace  = result["intermediate_steps"]  # list of (action, observation)
            except Exception as e:
                st.error(f"An error occurred while processing your question: {e}")
                result = None
                answer = None
                trace = None

        #  Display answer with timestamp and sources
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        st.markdown(f"**You asked ({timestamp}):** {query}")
        st.markdown("**MedBot says:**")
        st.write(answer)

        #  Show sources
        st.markdown("#### 📑 Sources")
        for doc in result.get("source_documents", []):
            snippet = doc.page_content[:200].replace("\n", " ")
            st.markdown(f"- _…{snippet}…_")

        #  Show intermediate reasoning trace
        with st.expander("🔎 Show reasoning trace"):
            for i, (action, obs) in enumerate(trace, start=1):
                st.markdown(f"**Step {i}** — Tool: `{action.tool}` Input: `{action.tool_input}`")
                st.markdown(f"> Observation: {obs}")

        #  Save to history and memory only if answer is available
        if answer is not None:
            st.session_state.history.append((query, answer, timestamp))
            st.session_state.memory.chat_memory.add_user_message(query)
            st.session_state.memory.chat_memory.add_ai_message(answer)

if st.session_state.history:
    st.markdown("---")
    st.markdown("### 🕘 Conversation History")
    for question, answer, timestamp in st.session_state.history[::-1]:
        st.markdown(f"**{timestamp}** — You: {question}")
        st.markdown(f"**{timestamp}** — MedBot: {answer}")
    