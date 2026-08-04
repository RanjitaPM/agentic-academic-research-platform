import os
import re
import tempfile
from typing import Any, Dict, List, TypedDict

import arxiv
import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.messages import SystemMessage
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langgraph.graph import END, StateGraph
from sentence_transformers import CrossEncoder
from tavily import TavilyClient

# --- Streamlit Page Configuration ---
st.set_page_config(
    page_title="Agentic Academic Research Platform",
    page_icon="🎓",
    layout="wide",
)

# --- 1. CONFIGURATION & ENVIRONMENT SETUP ---
# Safely pull secrets from Streamlit secrets (or fallback to environment variables)
groq_key = st.secrets.get("GROQ_BEC_API_KEYS") or os.getenv("GROQ_BEC_API_KEYS")
TAVILY_API_KEY = st.secrets.get("TAVILY_API_KEY") or os.getenv("TAVILY_API_KEY")

@st.cache_resource
def load_models():
    """Cache models so they don't reload on every Streamlit interaction."""
    llm = ChatGroq(
        model="llama-3.3-70b-versatile",
        temperature=0.2,
        api_key=groq_key,
    )
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    reranker = CrossEncoder("BAAI/bge-reranker-base")
    
    tavily = TavilyClient(api_key=TAVILY_API_KEY) if TAVILY_API_KEY else None
    return llm, embeddings, reranker, tavily

llm, embeddings, reranker, tavily_client = load_models()


# --- 2. VECTOR STORE & RAG ENGINE ---
class KnowledgeBase:
    def __init__(self):
        if "vector_store" not in st.session_state:
            st.session_state.vector_store = None

    @property
    def vector_store(self):
        return st.session_state.vector_store

    @vector_store.setter
    def vector_store(self, value):
        st.session_state.vector_store = value

    def ingest_pdfs(self, uploaded_files) -> str:
        all_docs = []
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000, chunk_overlap=150
        )

        for uploaded_file in uploaded_files:
            # Save Streamlit UploadedFile to a temporary file on disk
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
                tmp_file.write(uploaded_file.getvalue())
                tmp_path = tmp_file.name

            try:
                loader = PyPDFLoader(tmp_path)
                raw_docs = loader.load()
                file_name = uploaded_file.name

                for doc in raw_docs:
                    doc.metadata["source"] = file_name
                    # Basic regex year extraction
                    year_match = re.search(r"\b(19|20)\d{2}\b", doc.page_content)
                    doc.metadata["year"] = year_match.group(0) if year_match else "Unknown"

                chunks = text_splitter.split_documents(raw_docs)
                all_docs.extend(chunks)
            finally:
                os.remove(tmp_path)

        if not all_docs:
            return "No valid document content extracted."

        if self.vector_store is None:
            self.vector_store = FAISS.from_documents(all_docs, embeddings)
        else:
            self.vector_store.add_documents(all_docs)

        return f"Indexed {len(all_docs)} document chunks from {len(uploaded_files)} PDF(s)."

    def hybrid_retrieve(
        self, query: str, top_k: int = 5, year_filter: str = None
    ) -> List[Document]:
        if self.vector_store is None:
            return []

        # Semantic similarity search
        fetch_k = top_k * 3
        initial_docs = self.vector_store.similarity_search(query, k=fetch_k)

        # Metadata filtering
        filtered_docs = initial_docs
        if year_filter and year_filter != "All":
            filtered_docs = [
                d for d in initial_docs if d.metadata.get("year") == year_filter
            ]
            if not filtered_docs:
                filtered_docs = initial_docs  # Fallback

        if not filtered_docs:
            return []

        # Reranking stage using CrossEncoder
        pairs = [[query, doc.page_content] for doc in filtered_docs]
        scores = reranker.predict(pairs)

        scored_docs = sorted(
            zip(scores, filtered_docs), key=lambda x: x[0], reverse=True
        )
        return [doc for _, doc in scored_docs[:top_k]]


kb = KnowledgeBase()


# --- 3. DISCOVERY TOOLS ---
def discover_external_papers(query: str) -> List[Dict[str, Any]]:
    results = []

    # 1. arXiv Search
    try:
        client = arxiv.Client()
        search = arxiv.Search(
            query=query, max_results=2, sort_by=arxiv.SortCriterion.Relevance
        )
        for paper in client.results(search):
            results.append({
                "title": paper.title,
                "authors": [a.name for a in paper.authors],
                "summary": paper.summary.replace("\n", " ")[:400],
                "url": paper.pdf_url,
                "source": "arXiv",
            })
    except Exception as e:
        st.warning(f"arXiv warning: {e}")

    # 2. Tavily Web Search
    if tavily_client:
        try:
            response = tavily_client.search(
                query=f"academic research paper {query}", max_results=2
            )
            for res in response.get("results", []):
                results.append({
                    "title": res.get("title", "Web Paper"),
                    "authors": ["Web Author"],
                    "summary": res.get("content", "")[:400],
                    "url": res.get("url", ""),
                    "source": "Tavily Search",
                })
        except Exception as e:
            st.warning(f"Tavily API search bypassed: {e}")

    return results


# --- 4. LANGGRAPH MULTI-AGENT STATE DEFINITION ---
class ResearchState(TypedDict):
    topic: str
    uploaded_files: List[str]
    discovered_papers: List[Dict[str, Any]]
    rag_context: str
    review_matrix: str
    research_gaps: List[str]
    paper_draft: str
    logs: List[str]


# --- 5. AGENT NODES ---
def discovery_agent(state: ResearchState) -> Dict[str, Any]:
    topic = state["topic"]
    logs = state.get("logs", []) + ["🔍 [Discovery Agent] Fetching papers..."]

    papers = discover_external_papers(topic)
    logs.append(f"Found {len(papers)} papers from arXiv and Tavily.")

    rag_docs = kb.hybrid_retrieve(topic, top_k=4)
    rag_context = "\n---\n".join([
        f"Source: {d.metadata.get('source')}\nContent: {d.page_content}"
        for d in rag_docs
    ])

    return {
        "discovered_papers": papers,
        "rag_context": rag_context,
        "logs": logs,
    }


def review_agent(state: ResearchState) -> Dict[str, Any]:
    logs = state.get("logs", []) + [
        "📊 [Review Agent] Synthesizing literature matrix..."
    ]

    context_blocks = []
    for p in state["discovered_papers"]:
        context_blocks.append(
            f"Title: {p['title']}\nSource: {p['source']}\nSummary:"
            f" {p['summary']}\nURL: {p['url']}"
        )

    if state["rag_context"]:
        context_blocks.append(f"Local PDFs Context:\n{state['rag_context']}")

    combined_context = "\n\n".join(context_blocks)

    prompt = f"""
    Analyze the following literature sources for the topic "{state['topic']}".
    Create a Markdown Literature Review Matrix comparing the papers across these parameters:
    1. Primary Methodology / Approach
    2. Key Dataset or Evaluation Setup
    3. Core Findings
    4. Notable Limitations

    Context:
    {combined_context}
    """

    response = llm.invoke([SystemMessage(content=prompt)])
    return {"review_matrix": response.content, "logs": logs}


def gap_analysis_agent(state: ResearchState) -> Dict[str, Any]:
    logs = state.get("logs", []) + [
        "🧩 [Gap Analysis Agent] Identifying research gaps..."
    ]

    prompt = f"""
    Based on the following Literature Review Matrix for topic "{state['topic']}":
    
    {state['review_matrix']}

    Identify 3 concrete research gaps or unaddressed limitations in current literature.
    For each gap, propose a novel research direction or algorithmic solution.
    Output the result as a numbered list.
    """

    response = llm.invoke([SystemMessage(content=prompt)])
    gaps = [
        line.strip()
        for line in response.content.split("\n")
        if line.strip() and line.strip()[0].isdigit()
    ]

    return {"research_gaps": gaps, "logs": logs}


def writer_agent(state: ResearchState) -> Dict[str, Any]:
    logs = state.get("logs", []) + [
        "✍️ [Writer Agent] Generating IEEE/ACM style paper draft..."
    ]

    references = []
    for idx, p in enumerate(state["discovered_papers"], 1):
        ref_str = f"[{idx}] {', '.join(p['authors'])}. '{p['title']}'. {p['source']}. Available: {p['url']}"
        references.append(ref_str)

    ref_text = "\n".join(references)
    gaps_text = "\n".join(state["research_gaps"])

    prompt = f"""
    Write a formal research paper draft in IEEE/ACM style on the topic "{state['topic']}".
    
    Incorporate the following sections:
    1. Title & Abstract
    2. Introduction (referencing existing work)
    3. Literature Review Synthesis (referencing in-text citations like [1], [2])
    4. Identified Research Gaps & Proposed Methodology
    5. Expected Experimental Setup
    6. Conclusion
    7. References

    Literature Matrix:
    {state['review_matrix']}

    Identified Gaps:
    {gaps_text}

    Available Reference Index for In-text Citations:
    {ref_text}
    """

    response = llm.invoke([SystemMessage(content=prompt)])
    return {"paper_draft": response.content, "logs": logs}


# --- 6. GRAPH ASSEMBLY ---
@st.cache_resource
def build_workflow():
    builder = StateGraph(ResearchState)
    builder.add_node("discovery", discovery_agent)
    builder.add_node("review", review_agent)
    builder.add_node("gap_analysis", gap_analysis_agent)
    builder.add_node("writer", writer_agent)

    builder.set_entry_point("discovery")
    builder.add_edge("discovery", "review")
    builder.add_edge("review", "gap_analysis")
    builder.add_edge("gap_analysis", "writer")
    builder.add_edge("writer", END)

    return builder.compile()

workflow = build_workflow()


# --- 7. STREAMLIT USER INTERFACE ---
st.title("🎓 Agentic Academic Research Platform")
st.markdown(
    "An automated assistant combining hybrid RAG, multi-agent literature analysis, gap detection, and IEEE draft generation."
)

# Sidebar Inputs
st.sidebar.header("Configuration & Inputs")
topic_input = st.sidebar.text_input(
    "Research Topic / Query",
    placeholder="e.g., Federated Learning for Edge IoT Privacy",
)

file_uploader = st.sidebar.file_uploader(
    "Upload Reference PDFs", type=["pdf"], accept_multiple_files=True
)

run_button = st.sidebar.button("🚀 Run Pipeline", use_container_width=True)

# Layout Tabs
tab1, tab2, tab3, tab4 = st.tabs(
    ["📊 Literature Matrix", "🧩 Research Gaps", "📄 IEEE Paper Draft", "📜 Execution Logs"]
)

# Pipeline Execution Logic
if run_button:
    if not topic_input.strip():
        st.sidebar.error("Please enter a research topic first.")
    else:
        logs_output = []
        with st.spinner("Processing pipeline... Please wait."):
            
            # Step A: Ingest PDFs
            if file_uploader:
                ingest_msg = kb.ingest_pdfs(file_uploader)
                logs_output.append(f"📄 [PDF Ingestion] {ingest_msg}")
            else:
                logs_output.append("ℹ️ No PDF files uploaded. Proceeding with external APIs.")

            initial_state: ResearchState = {
                "topic": topic_input,
                "uploaded_files": [f.name for f in file_uploader] if file_uploader else [],
                "discovered_papers": [],
                "rag_context": "",
                "review_matrix": "",
                "research_gaps": [],
                "paper_draft": "",
                "logs": logs_output,
            }

            # Step B: Run LangGraph Workflow
            final_state = workflow.invoke(initial_state)

            # Save state results into session state so switching tabs doesn't reset them
            st.session_state["results"] = final_state

if "results" in st.session_state:
    results = st.session_state["results"]

    with tab1:
        st.markdown(results.get("review_matrix", "No matrix generated yet."))

    with tab2:
        gaps = results.get("research_gaps", [])
        if gaps:
            for gap in gaps:
                st.markdown(gap)
        else:
            st.info("No research gaps extracted.")

    with tab3:
        st.markdown(results.get("paper_draft", "No draft generated yet."))

    with tab4:
        st.code("\n".join(results.get("logs", [])), language="text")
else:
    with tab1:
        st.info("Run the pipeline from the sidebar to display the literature comparison matrix.")
    with tab2:
        st.info("Run the pipeline to extract research gaps.")
    with tab3:
        st.info("Run the pipeline to generate the paper draft.")
    with tab4:
        st.info("Execution logs will appear here once you run the pipeline.")
