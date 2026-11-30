import hashlib
import json
import os
from datetime import datetime
from dotenv import load_dotenv
import streamlit as st
from pydantic import BaseModel, Field
from pypdf import PdfReader
import numpy as np
import faiss
from openai import OpenAI
from crewai import Agent, Task, Crew, Process
from crewai.tools import tool
from crewai_tools import SerperDevTool

# ---------------------------------------------------------------------------
# 1. Load Environment Variables from .env & Page Configuration
# ---------------------------------------------------------------------------
load_dotenv()

st.set_page_config(
    page_title="Multi-Agent Customer Support (FAISS RAG)",
    page_icon="🤖",
    layout="wide",
)

DATA_DIR = "data"
FAISS_DIR = os.path.join("vector_db", "company_policies")
FAISS_INDEX_PATH = os.path.join(FAISS_DIR, "index.faiss")
CHUNKS_META_PATH = os.path.join(FAISS_DIR, "chunks.json")
MANIFEST_PATH = os.path.join(FAISS_DIR, "manifest.json")
EMBEDDING_MODEL = "text-embedding-3-small"
LOG_FILE_PATH = "support_log.txt"


def check_api_keys() -> list[str]:
    """Verify required API keys are loaded from .env / environment variables."""
    required_keys = ["OPENAI_API_KEY", "SERPER_API_KEY"]
    return [key for key in required_keys if not os.getenv(key)]


def get_openai_client() -> OpenAI:
    """Return an OpenAI client initialized from environment variables."""
    return OpenAI(api_key=os.getenv("OPENAI_API_KEY"))


# ---------------------------------------------------------------------------
# 2. FAISS Vector Database Ingestion & Indexing for ./data/*.pdf
# ---------------------------------------------------------------------------
def get_data_pdf_files() -> list[str]:
    """Ensure ./data exists and return sorted paths of all PDF files in it."""
    os.makedirs(DATA_DIR, exist_ok=True)
    return sorted(
        os.path.join(DATA_DIR, fname)
        for fname in os.listdir(DATA_DIR)
        if fname.lower().endswith(".pdf") and os.path.isfile(os.path.join(DATA_DIR, fname))
    )


def compute_folder_fingerprint(pdf_files: list[str]) -> str:
    """Compute a deterministic hash over filenames, sizes, and mtimes in ./data."""
    hasher = hashlib.sha256()
    for path in pdf_files:
        stat = os.stat(path)
        payload = f"{os.path.basename(path)}|{stat.st_size}|{stat.st_mtime_ns}"
        hasher.update(payload.encode("utf-8"))
    return hasher.hexdigest()


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 150) -> list[str]:
    """Split extracted page text into overlapping character chunks."""
    cleaned = " ".join(text.split())
    if not cleaned:
        return []
    chunks = []
    start = 0
    step = max(1, chunk_size - overlap)
    while start < len(cleaned):
        end = start + chunk_size
        chunks.append(cleaned[start:end])
        start += step
    return chunks


def embed_texts(texts: list[str], batch_size: int = 100) -> np.ndarray:
    """Embed text chunks via OpenAI and return L2-normalized float32 vectors."""
    if not texts:
        return np.zeros((0, 1536), dtype=np.float32)

    client = get_openai_client()
    all_vectors: list[list[float]] = []

    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        response = client.embeddings.create(model=EMBEDDING_MODEL, input=batch)
        for item in response.data:
            all_vectors.append(item.embedding)

    vectors = np.array(all_vectors, dtype=np.float32)
    faiss.normalize_L2(vectors)
    return vectors


def load_faiss_store() -> tuple[faiss.Index | None, list[dict]]:
    """Load persisted FAISS index and chunk metadata if both exist."""
    if os.path.exists(FAISS_INDEX_PATH) and os.path.exists(CHUNKS_META_PATH):
        index = faiss.read_index(FAISS_INDEX_PATH)
        with open(CHUNKS_META_PATH, "r", encoding="utf-8") as f:
            chunks_meta = json.load(f)
        return index, chunks_meta
    return None, []


def sync_policy_vector_db(force_rebuild: bool = False) -> dict:
    """
    Index all PDFs in ./data into a persistent FAISS vector store.
    Skips re-embedding if ./data fingerprint matches the saved manifest.
    """
    pdf_files = get_data_pdf_files()
    fingerprint = compute_folder_fingerprint(pdf_files)

    saved_manifest = {}
    if os.path.exists(MANIFEST_PATH):
        try:
            with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
                saved_manifest = json.load(f)
        except Exception:
            saved_manifest = {}

    index, chunks_meta = load_faiss_store()
    if (
        not force_rebuild
        and saved_manifest.get("fingerprint") == fingerprint
        and index is not None
        and len(chunks_meta) > 0
    ):
        return {
            "status": "up_to_date",
            "pdf_count": len(pdf_files),
            "chunk_count": len(chunks_meta),
            "files": [os.path.basename(p) for p in pdf_files],
        }

    records: list[dict] = []
    texts: list[str] = []

    for pdf_path in pdf_files:
        filename = os.path.basename(pdf_path)
        reader = PdfReader(pdf_path)
        for page_idx, page in enumerate(reader.pages, start=1):
            page_text = page.extract_text() or ""
            for chunk_idx, chunk in enumerate(chunk_text(page_text)):
                records.append(
                    {
                        "id": f"{filename}::p{page_idx}::c{chunk_idx}",
                        "source_file": filename,
                        "page": page_idx,
                        "chunk": chunk_idx,
                        "text": chunk,
                    }
                )
                texts.append(chunk)

    os.makedirs(FAISS_DIR, exist_ok=True)

    if texts:
        vectors = embed_texts(texts)
        dim = vectors.shape[1]
        faiss_index = faiss.IndexFlatIP(dim)
        faiss_index.add(vectors)
        faiss.write_index(faiss_index, FAISS_INDEX_PATH)
    else:
        if os.path.exists(FAISS_INDEX_PATH):
            os.remove(FAISS_INDEX_PATH)

    with open(CHUNKS_META_PATH, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)

    manifest_data = {
        "fingerprint": fingerprint,
        "updated_at": datetime.now().isoformat(),
        "pdf_count": len(pdf_files),
        "chunk_count": len(records),
        "files": [os.path.basename(p) for p in pdf_files],
    }
    with open(MANIFEST_PATH, "w", encoding="utf-8") as f:
        json.dump(manifest_data, f, indent=2)

    return {
        "status": "indexed",
        "pdf_count": len(pdf_files),
        "chunk_count": len(records),
        "files": [os.path.basename(p) for p in pdf_files],
    }


# ---------------------------------------------------------------------------
# 3. CrewAI Tools & Pydantic Output Schema
# ---------------------------------------------------------------------------
@tool("Search Company Policies")
def search_company_policies(question: str) -> str:
    """
    Searches the FAISS vector index built from company policy & catalog PDFs in ./data
    and returns the most relevant excerpts with source file, page, and score.
    """
    index, chunks_meta = load_faiss_store()
    if index is None or index.ntotal == 0 or not chunks_meta:
        return "No documents are currently indexed in the FAISS vector database."

    query_vec = embed_texts([question])
    top_k = min(5, index.ntotal)
    scores, indices = index.search(query_vec, top_k)

    formatted = []
    for rank, (score, idx) in enumerate(zip(scores[0], indices[0]), start=1):
        if idx < 0 or idx >= len(chunks_meta):
            continue
        item = chunks_meta[idx]
        src = item.get("source_file", "unknown.pdf")
        page = item.get("page", "?")
        text = item.get("text", "")
        formatted.append(
            f"[Excerpt {rank} | Source: {src}, Page {page} | Similarity: {score:.3f}]\n{text}"
        )

    if not formatted:
        return "No relevant excerpts found in the indexed documents."

    return "\n\n".join(formatted)


@tool("Save Support Log")
def save_support_log(query: str, assistant_answer: str, web_search_answer: str) -> str:
    """
    Creates support_log.txt automatically if it does not exist, and appends
    the user's query, the Assistant answer, and the Web Search Assistant answer.
    """
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    entry = (
        f"{'=' * 70}\n"
        f"TIMESTAMP: {timestamp}\n"
        f"QUERY: {query}\n"
        f"{'-' * 70}\n"
        f"[1. ASSISTANT ANSWER (FAISS RAG + Knowledge)]\n{assistant_answer}\n"
        f"{'-' * 70}\n"
        f"[2. WEB SEARCH ASSISTANT ANSWER (Live Web)]\n{web_search_answer}\n"
        f"{'=' * 70}\n\n"
    )
    with open(LOG_FILE_PATH, "a", encoding="utf-8") as f:
        f.write(entry)
    return f"Successfully saved support entry to {LOG_FILE_PATH}."


class FinalSupportResponse(BaseModel):
    assistant_answer: str = Field(
        ..., description="The complete answer generated by the Assistant agent."
    )
    web_search_answer: str = Field(
        ..., description="The complete answer generated by the Web Search Assistant agent."
    )


# ---------------------------------------------------------------------------
# 4. CrewAI Setup (Sequential Crew: Assistant -> Web Search -> Entry Agent)
# ---------------------------------------------------------------------------
def run_support_crew(user_query: str, has_indexed_policies: bool) -> FinalSupportResponse:
    search_tool = SerperDevTool()

    assistant_tools = [search_company_policies] if has_indexed_policies else []

    # Agent 1: Assistant (Grounded via FAISS RAG over ./data PDFs + LLM knowledge)
    assistant_agent = Agent(
        role="Assistant",
        goal=(
            "Answer the customer's query accurately by retrieving relevant company "
            "policy and product passages from the FAISS vector database first, "
            "supplemented by your internal knowledge when needed."
        ),
        backstory=(
            "You are a customer support specialist grounded in official company "
            "documents indexed in a FAISS vector store. Always call 'Search Company "
            "Policies' when documents are available, cite the source file and page "
            "number where helpful, and state clearly if information is not in the PDFs."
        ),
        tools=assistant_tools,
        verbose=True,
        allow_delegation=False,
    )

    # Agent 2: Web Search Assistant (Searches the web and answers from results)
    web_search_agent = Agent(
        role="Web Search Assistant",
        goal="Search the web for the customer's query and generate an up-to-date answer based on the search results.",
        backstory=(
            "You are an expert online researcher for customer support. You always "
            "verify facts and find the latest information on the web before crafting "
            "a thorough, well-grounded answer."
        ),
        tools=[search_tool],
        verbose=True,
        allow_delegation=False,
    )

    # Agent 3: Entry Agent (Saves query + both answers to .txt and returns both to UI)
    entry_agent = Agent(
        role="Entry Agent",
        goal=(
            "Save the original query, the Assistant's answer, and the Web Search "
            "Assistant's answer to a .txt file using the Save Support Log tool, "
            "and return both answers cleanly."
        ),
        backstory=(
            "You are a meticulous documentation and quality-assurance agent. You ensure "
            "every customer interaction is permanently logged to disk without altering "
            "the substance of either agent's response."
        ),
        tools=[save_support_log],
        verbose=True,
        allow_delegation=False,
    )

    # Task 1: FAISS Policy RAG + Knowledge Answer
    rag_instruction = (
        "Use the 'Search Company Policies' tool to retrieve relevant sections from "
        "the FAISS-indexed PDF documents in ./data, and combine them with your "
        "knowledge to answer:\n\n"
        if has_indexed_policies
        else "Answer directly from your own knowledge (no PDFs currently indexed in ./data):\n\n"
    )
    task_direct_answer = Task(
        description=f"{rag_instruction}Query: '{user_query}'",
        expected_output="A clear, accurate answer grounded in retrieved documents (if available) and model knowledge.",
        agent=assistant_agent,
    )

    # Task 2: Web Search Answer
    task_web_search = Task(
        description=(
            f"Search the web for the following customer query and generate an answer "
            f"based on the search results:\n\nQuery: '{user_query}'"
        ),
        expected_output="A comprehensive, up-to-date answer backed by web search results.",
        agent=web_search_agent,
    )

    # Task 3: Save to .txt and Return Both Answers
    task_log_and_return = Task(
        description=(
            f"Take the original customer query ('{user_query}'), the Assistant's answer "
            f"from the first task, and the Web Search Assistant's answer from the second task.\n"
            f"1. Call the 'Save Support Log' tool with the exact query, assistant_answer, and web_search_answer.\n"
            f"2. Return both complete answers in the required structured format so they can be displayed in the UI."
        ),
        expected_output="Structured output containing both the assistant_answer and web_search_answer.",
        agent=entry_agent,
        context=[task_direct_answer, task_web_search],
        output_pydantic=FinalSupportResponse,
    )

    support_crew = Crew(
        agents=[assistant_agent, web_search_agent, entry_agent],
        tasks=[task_direct_answer, task_web_search, task_log_and_return],
        process=Process.sequential,
        verbose=True,
    )

    result = support_crew.kickoff()
    return result.pydantic


# ---------------------------------------------------------------------------
# 5. Streamlit User Interface
# ---------------------------------------------------------------------------
def main():
    st.title("🤖 Multi-Agent Customer Support System")
    st.caption("Powered by **CrewAI** (Sequential Process), **FAISS Vector RAG**, & **Streamlit**")

    missing_keys = check_api_keys()

    with st.sidebar:
        st.header("Knowledge Base (`./data`)")
        pdf_files = get_data_pdf_files()
        st.caption(f"Folder: `{os.path.abspath(DATA_DIR)}`")

        if pdf_files:
            st.write("**PDFs in `./data`:**")
            for f in pdf_files:
                st.write(f"- `{os.path.basename(f)}`")
        else:
            st.info("No PDF files found in `./data` yet. Drop PDFs into `./data` and rebuild.")

        force_reindex = st.button("🔄 Rebuild FAISS Index from `./data`")

        db_info = None
        if not missing_keys:
            try:
                db_info = sync_policy_vector_db(force_rebuild=force_reindex)
                st.success(
                    f"FAISS index ready: **{db_info['chunk_count']}** chunks across "
                    f"**{db_info['pdf_count']}** PDF(s)."
                )
            except Exception as e:
                st.error(f"FAISS indexing failed: {e}")

        st.divider()
        st.header("Support Log File")
        if os.path.exists(LOG_FILE_PATH):
            with open(LOG_FILE_PATH, "r", encoding="utf-8") as f:
                log_contents = f.read()
            st.download_button(
                label="📥 Download support_log.txt",
                data=log_contents,
                file_name=LOG_FILE_PATH,
                mime="text/plain",
            )
        else:
            st.write("`support_log.txt` will be created automatically on your first query.")

    with st.form("support_query_form"):
        user_query = st.text_area(
            "Enter your customer support query or task:",
            placeholder="e.g., What ergonomic office chairs do we carry and what are their prices and warranties?",
            height=100,
        )
        submitted = st.form_submit_button("Submit Query", type="primary")

    if submitted:
        if missing_keys:
            raise EnvironmentError(f"Missing required environment variables: {', '.join(missing_keys)}")
        if not user_query.strip():
            st.warning("Please enter a query before submitting.")
            return

        has_indexed = bool(db_info and db_info.get("chunk_count", 0) > 0)

        with st.status("Running Sequential Multi-Agent Crew...", expanded=True) as status:
            if has_indexed:
                st.write("📚 **Agent 1 (Assistant):** Retrieving document chunks from FAISS index...")
            else:
                st.write("🧠 **Agent 1 (Assistant):** Generating answer from model knowledge...")
            st.write("🌐 **Agent 2 (Web Search Assistant):** Searching the web for live information...")
            st.write("💾 **Agent 3 (Entry Agent):** Saving responses to `support_log.txt`...")

            try:
                final_output = run_support_crew(user_query.strip(), has_indexed_policies=has_indexed)
                status.update(
                    label="All 3 agents completed successfully!",
                    state="complete",
                    expanded=False,
                )
            except Exception as e:
                status.update(label="Crew execution failed.", state="error")
                st.error(f"An error occurred: {e}")
                return

        st.success(f"Query and both answers saved to `{LOG_FILE_PATH}`.")
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("📚 Assistant Answer")
            st.caption("Grounded in `./data` PDF FAISS index + model knowledge")
            st.info(final_output.assistant_answer)

        with col2:
            st.subheader("🌐 Web Search Assistant Answer")
            st.caption("Generated from live web search results")
            st.success(final_output.web_search_answer)


if __name__ == "__main__":
    main()