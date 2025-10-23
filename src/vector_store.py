# vector_store.py
import logging
import os
from pathlib import Path
from typing import List

from langchain_community.document_loaders import PyPDFLoader, WebBaseLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.docstore.in_memory import InMemoryDocstore
from langchain.schema import Document

# Bedrock embeddings (Titan) via LangChain AWS
from langchain_aws import BedrockEmbeddings


# Ensure USER_AGENT is set to avoid AWS warnings
if "USER_AGENT" not in os.environ:
    os.environ["USER_AGENT"] = "rag_chatbot/1.0"

import faiss
import bs4

logger = logging.getLogger(__name__)
VECTOR_STORE_PATH = Path("faiss_index")


class VectorStore:
    """
    Vector store backed by FAISS and Amazon Bedrock embeddings (Titan).
    """

    def __init__(
        self,
        vector_store_path: Path = VECTOR_STORE_PATH,
        chunk_size: int = 500,
        chunk_overlap: int = 50,
        persist: bool = True,
        index_path: str = "faiss_index",
        embedding_model_id: str = "amazon.titan-embed-text-v2:0",  # fixed
        region_name: str | None = None,
        credentials_profile_name: str | None = None,
        normalize_embeddings: bool = False,
    ):
        self.vector_store_path = vector_store_path
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.persist = persist
        self.index_path = index_path

        # Default region/profile from env if not provided
        if region_name is None:
            region_name = os.getenv("AWS_REGION", "us-west-2")
        if credentials_profile_name is None:
            credentials_profile_name = os.getenv("AWS_PROFILE")

        try:
            self.embeddings_model = BedrockEmbeddings(
                model_id=embedding_model_id,
                region_name=region_name,
                credentials_profile_name=credentials_profile_name,
                normalize=normalize_embeddings,
            )
        except Exception as e:
            logger.error(f"Failed to initialize Bedrock embeddings: {e}")
            raise

        self._setup_vector_store()

    def _setup_vector_store(self) -> None:
        if self.vector_store_path.exists():
            try:
                self.vector_store = FAISS.load_local(
                    str(self.vector_store_path),
                    embeddings=self.embeddings_model,
                    allow_dangerous_deserialization=True,
                )
                return
            except Exception as e:
                logger.warning(f"Failed loading FAISS index, rebuilding: {e}")

        # Build fresh FAISS index with Titan v2 embeddings
        dim = len(self.embeddings_model.embed_query("hello world"))
        index = faiss.IndexFlatL2(dim)
        self.vector_store = FAISS(
            embedding_function=self.embeddings_model,
            index=index,
            docstore=InMemoryDocstore(),
            index_to_docstore_id={},
        )
        if self.persist:
            self.vector_store.save_local(self.index_path)

    def load_documents(self, data_path: str) -> List[Document]:
        documents: List[Document] = []
        for pdf_path in Path(data_path).glob("*.pdf"):
            documents.extend(self.load_document(pdf_path))
        return documents

    def add_documents(self, documents: List[Document]) -> List[Document]:
        chunks = self.chunk_documents(documents)
        self.vector_store.add_documents(chunks)
        if self.persist:
            self.vector_store.save_local(self.index_path)
        return chunks

    def chunk_documents(self, documents: List[Document]) -> List[Document]:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size, chunk_overlap=self.chunk_overlap
        )
        return splitter.split_documents(documents)

    def load_document(self, pdf_path: Path) -> List[Document]:
        loader = PyPDFLoader(str(pdf_path))
        docs = loader.load()
        return docs if isinstance(docs, list) else [docs]

    def add_document(self, filePath: Path) -> List[Document]:
        docs = self.load_document(filePath)
        return self.add_documents(docs)

    def similarity_search(self, question: str, k: int) -> List[Document]:
        return self.vector_store.similarity_search(question, k=k)

    def as_retriever(self):
        return self.vector_store.as_retriever()

    def index_websites(self, urls: list[str]) -> List[Document]:
        docs = self.website_to_documents(urls)
        return self.add_documents(docs)

    def website_to_documents(self, urls: list[str]) -> list[Document]:
        loader = WebBaseLoader(
            web_paths=urls,
            bs_kwargs=dict(
                parse_only=bs4.SoupStrainer(
                    class_=("post-content", "post-title", "post-header")
                )
            ),
        )
        return loader.load()
