import os
import json
from pathlib import Path
from typing import List, Union

import boto3
from langchain.schema import HumanMessage, AIMessage, SystemMessage, BaseMessage
from langchain_community.document_loaders import PyPDFLoader, WebBaseLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_aws import BedrockEmbeddings  # Use langchain-aws for BedrockEmbeddings

class VectorStoreHandler:
    """Simple FAISS vector store using Bedrock embeddings."""
    def __init__(self, index_dir: str = "vector_index"):
        self.index_dir = Path(index_dir)
        self.index_dir.mkdir(exist_ok=True)
        self.vector_store = None
        self.embeddings = BedrockEmbeddings()  # Assumes AWS credentials/region are configured

        try:
            if (self.index_dir / "index.faiss").exists():
                self.vector_store = FAISS.load_local(
                    str(self.index_dir),
                    self.embeddings,
                    allow_dangerous_deserialization=True
                )
        except Exception as e:
            print(f"Vector store load failed: {e}")  # Log without crashing

    def index_documents(self, documents: List):
        if not documents:
            return
        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
        docs = splitter.split_documents(documents)

        if self.vector_store:
            self.vector_store.add_documents(docs)
        else:
            self.vector_store = FAISS.from_documents(docs, self.embeddings)

        self.vector_store.save_local(str(self.index_dir))

    def index_pdf(self, pdf_path: Path):
        loader = PyPDFLoader(str(pdf_path))
        documents = loader.load()
        self.index_documents(documents)

    def index_websites(self, urls: List[str]):
        docs = []
        for url in urls:
            loader = WebBaseLoader(url)
            docs.extend(loader.load())
        self.index_documents(docs)

    def query(self, query: str, k: int = 4) -> List[str]:
        if not self.vector_store:
            return []
        docs = self.vector_store.similarity_search(query, k=k)
        return [d.page_content for d in docs]

class LLMRAGHandler:
    """Claude Sonnet via AWS Bedrock (Messages API) + vector retrieval."""
    def __init__(
        self,
        model_arn: str = "arn:aws:bedrock:us-west-2:YOUR_ACCOUNT_ID:inference-profile/us.anthropic.claude-sonnet-4-20250514-v1:0",
        max_tokens: int = 1000,
        temperature: float = 0.0,
        anthropic_version: str = "bedrock-2023-05-31"  # Required for Claude models
    ):
        self.model_arn = model_arn
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.anthropic_version = anthropic_version
        self.client = boto3.client("bedrock-runtime", region_name="us-west-2")
        self.vector_store = VectorStoreHandler()

        self.system_prompt = (
           "You are a helpful assistant for document-based question answering."  
"Your primary responsibility is to answer using the retrieved context."  
"If the context does not fully answer the question, you may include additional reasoning or general knowledge,"  
"but clearly separate it by saying 'Outside knowledge:' before that part."  

"Guidelines:"  
"- Start with what the retrieved context provides."  
"- If additional information is included, mark it clearly as outside knowledge."   
"- Ensure factual accuracy and avoid speculation."  

        )

        self.history: List[Union[HumanMessage, AIMessage, SystemMessage]] = []

    def add_pdf_to_context(self, pdf_path: Path):
        self.vector_store.index_pdf(pdf_path)

    def add_websites_to_context(self, urls: List[str]):
        self.vector_store.index_websites(urls)

    def generate_response(self, query: str) -> str:
        # Retrieve context
        retrieved_docs = self.vector_store.query(query)
        context_text = "\n\n".join(retrieved_docs)

        # Build messages
        messages = [{"role": "user", "content": f"{query}\n\nContext:\n{context_text}"}]

        # Build payload for Claude Sonnet Messages API
        payload = {
            "system": self.system_prompt,
            "messages": messages,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "anthropic_version": self.anthropic_version
        }

        # Debug: Print payload for verification
        print(json.dumps(payload, indent=2))

        try:
            # Call Bedrock API
            response = self.client.invoke_model(
                modelId=self.model_arn,
                body=json.dumps(payload),
                contentType="application/json",
                accept="application/json"
            )

            # Extract answer from response
            response_body = json.loads(response.get("body").read().decode("utf-8"))
            answer_text = response_body.get("content", [{}])[0].get("text", "")

        except Exception as e:
            print(f"Bedrock invocation failed: {e}")
            answer_text = "Error generating response. Check AWS credentials, model access, and region."

        # Update history
        self.history.append(HumanMessage(content=query))
        self.history.append(AIMessage(content=answer_text))
        return answer_text

    def get_history(self) -> List[BaseMessage]:
        return self.history

    def reset(self):
        self.history = []
