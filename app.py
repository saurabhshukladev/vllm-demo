import streamlit as st
import tempfile
import os
import requests
from langchain_openai import ChatOpenAI
from langchain_community.document_loaders import WebBaseLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate

st.set_page_config(page_title="RAG Agent Demo", page_icon="🤖", layout="wide")
st.title("🤖 RAG Agent Demo (vLLM Backend)")

st.sidebar.header("Configuration")
# Config parameter for vLLM Server URL
vllm_server_url = st.sidebar.text_input("vLLM Server URL", "http://localhost:8000/v1")


@st.cache_data(ttl=5)
def get_vllm_models(url):
    try:
        import requests

        models = requests.get(f"{url}/models", timeout=2).json()
        return [m["id"] for m in models["data"]]
    except Exception:
        return ["Qwen/Qwen2.5-0.5B-Instruct"]


available_models = get_vllm_models(vllm_server_url)
model_name = st.sidebar.selectbox("Select Model", available_models)

st.sidebar.markdown("---")
st.sidebar.header("Data Source")
source_url = st.sidebar.text_input(
    "Source URL for RAG", "https://en.wikibooks.org/wiki/Monopoly/Official_Rules"
)

if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None

if st.sidebar.button("Load & Process URL"):
    with st.spinner("Loading and processing documents..."):
        try:
            # 1. Load document
            if source_url.lower().endswith(".pdf"):
                if source_url.startswith("http"):
                    headers = {
                        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"
                    }
                    response = requests.get(source_url, headers=headers)
                    response.raise_for_status()
                    with tempfile.NamedTemporaryFile(
                        delete=False, suffix=".pdf"
                    ) as temp_file:
                        temp_file.write(response.content)
                        temp_path = temp_file.name
                    loader = PyPDFLoader(temp_path)
                    docs = loader.load()
                    os.remove(temp_path)
                else:
                    loader = PyPDFLoader(source_url)
                    docs = loader.load()
            else:
                loader = WebBaseLoader(source_url)
                docs = loader.load()

            # 2. Split document
            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=1000, chunk_overlap=200
            )
            splits = text_splitter.split_documents(docs)

            # 3. Create embeddings and vector store using sentence-transformers (CPU friendly)
            embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
            vectorstore = FAISS.from_documents(splits, embeddings)
            st.session_state.vectorstore = vectorstore

            st.sidebar.success("URL processed successfully!")
        except Exception as e:
            st.sidebar.error(f"Error processing URL: {e}")

if st.session_state.vectorstore:
    st.write("### Ask questions based on the loaded URL")

    user_query = st.text_input(
        "Enter your question:", placeholder="What is this document about?"
    )

    if user_query:
        with st.spinner("Generating answer..."):
            try:
                # Initialize ChatOpenAI pointing to the vLLM server
                llm = ChatOpenAI(
                    base_url=vllm_server_url,
                    api_key="EMPTY",  # vLLM doesn't require an API key by default
                    model=model_name,
                    streaming=True,
                )

                system_prompt = (
                    "You are an assistant for question-answering tasks. "
                    "Use the following pieces of retrieved context to answer "
                    "the question. If you don't know the answer, say that you "
                    "don't know. Use three sentences maximum and keep the "
                    "answer concise.\n\n"
                    "{context}"
                )

                prompt = ChatPromptTemplate.from_messages(
                    [
                        ("system", system_prompt),
                        ("human", "{input}"),
                    ]
                )

                # Create Chains
                question_answer_chain = create_stuff_documents_chain(llm, prompt)
                retriever = st.session_state.vectorstore.as_retriever(
                    search_kwargs={"k": 3}
                )
                rag_chain = create_retrieval_chain(retriever, question_answer_chain)

                # Execute retrieval and generation
                response = rag_chain.invoke({"input": user_query})

                st.write("### Answer:")
                st.info(response["answer"])

                with st.expander("View Source Documents"):
                    for i, doc in enumerate(response["context"]):
                        st.markdown(f"**Chunk {i+1}**")
                        st.write(doc.page_content)
                        st.markdown("---")
            except Exception as e:
                st.error(
                    f"Error generating answer: {e}. Please make sure your vLLM server is running."
                )
else:
    st.info("👈 Please load a URL from the sidebar to start asking questions.")
