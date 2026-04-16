from uuid import uuid4
import warnings
from dotenv import load_dotenv
from pathlib import Path
from prompt import CUSTOM_PROMPT

from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains import create_retrieval_chain

from langchain_community.document_loaders import UnstructuredURLLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_groq import ChatGroq
from langchain_huggingface.embeddings import HuggingFaceEmbeddings

warnings.filterwarnings("ignore")

load_dotenv()

CHUNK_SIZE = 1000
EMBEDDING_MODEL = "distilbert-base-nli-mean-tokens"
COLLECTION_NAME = "real_estate"
VECTORSTORE_DIR = Path(__file__).parent / "resources/vectorstore"

llm = None
vector_store = None


def initialize_components():
    global llm, vector_store

    if llm is None:
        llm = ChatGroq(
            model="llama-3.3-70b-versatile",
            temperature=0.9,
            max_tokens=500
        )

    if vector_store is None:
        ef = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL,
            model_kwargs={"trust_remote_code": True}
        )

        vector_store = Chroma(
            collection_name=COLLECTION_NAME,
            persist_directory=str(VECTORSTORE_DIR),
            embedding_function=ef
        )


def process_urls(urls):
    """
    Scrape data from the supplied urls
    and store them in a vector db
    """

    yield "Initialize components"
    initialize_components()

    yield "Resetting vector_store"
    vector_store.reset_collection()

    yield "Load data"
    loader = UnstructuredURLLoader(urls=urls)
    data = loader.load()

    yield "Split text"
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        separators=["\n\n", "\n", ".", " "],
    )

    docs = text_splitter.split_documents(data)

    yield "Add docs to the vector db"
    uuids = [str(uuid4()) for _ in range(len(docs))]
    vector_store.add_documents(docs, ids=uuids)

    yield "Done adding docs to the vector db"


def generate_answer(query):
    global llm, vector_store

    if not vector_store:
        raise RuntimeError("vectorDB is not initialized")

    # Create QA chain using custom prompt
    qa_chain = create_stuff_documents_chain(llm, CUSTOM_PROMPT)

    # Create retriever
    retriever = vector_store.as_retriever(search_kwargs={"k": 8})

    # Create RAG chain
    rag_chain = create_retrieval_chain(retriever, qa_chain)

    # Run chain
    out = rag_chain.invoke({"input": query})

    # Safely extract output
    answer = out.get("answer", "")
    docs = out.get("context", [])

    sources = [d.metadata.get("source", "") for d in docs]
    sources_str = " ".join(sorted(set(s for s in sources if s)))

    return answer, sources_str


if __name__ == "__main__":
    urls = [
        "https://www.mortgageresearch.com/current-rates/mortgage-rates-today-mar-13-2026/",
        "https://www.mortgagenewsdaily.com/markets/mortgage-rates-03122026"]

    for status in process_urls(urls):
        print(status)

    query = "Give me a brief one paragraph summary of each article link uploaded."

    answer, sources = generate_answer(query)

    print(f"Question: {query}")
    print(f"\nAnswer: {answer}")
    print(f"\nSources: {sources}")