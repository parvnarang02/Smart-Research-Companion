# RAG Chatbot with AWS Bedrock

A Retrieval-Augmented Generation (RAG) chatbot that uses AWS Bedrock's Claude Sonnet model for intelligent document-based question answering. The application allows users to upload PDFs and add website URLs to create a knowledge base, then chat with the documents using natural language.

## Features

- 📄 **PDF Document Processing**: Upload and index PDF documents for retrieval
- 🌐 **Website Content Indexing**: Add website URLs to include web content in your knowledge base
- 🤖 **Claude Sonnet Integration**: Powered by AWS Bedrock's Claude Sonnet 4 model
- 🔍 **Vector Search**: Uses FAISS with Amazon Titan embeddings for efficient document retrieval
- 💬 **Streamlit UI**: Clean, interactive web interface for chatting
- 💾 **Conversation Persistence**: Saves chat history between sessions
- 🐳 **Docker Support**: Containerized deployment options

## Architecture

- **Frontend**: Streamlit web application
- **LLM**: AWS Bedrock Claude Sonnet 4
- **Embeddings**: Amazon Titan Text Embeddings v2
- **Vector Store**: FAISS with local persistence
- **Document Processing**: LangChain with PyPDF and WebBase loaders

## Prerequisites

- Python 3.8+
- AWS Account with Bedrock access
- AWS CLI configured with appropriate permissions
- Git

## Installation

1. **Clone the repository**:
   ```bash
   git clone <your-repo-url>
   cd rag_chatbot-main
   ```

2. **Create a virtual environment**:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r resources/requirements.txt
   ```

4. **Configure AWS credentials**:
   ```bash
   aws configure
   ```
   Or set environment variables:
   ```bash
   export AWS_ACCESS_KEY_ID=your_access_key
   export AWS_SECRET_ACCESS_KEY=your_secret_key
   export AWS_DEFAULT_REGION=us-west-2
   ```

5. **Set up environment variables** (optional):
   ```bash
   cp .env.example .env
   # Edit .env with your configuration
   ```

## Usage

1. **Start the application**:
   ```bash
   streamlit run src/chat_ui.py
   ```

2. **Open your browser** to `http://localhost:8501`

3. **Upload PDFs** using the sidebar file uploader

4. **Add website URLs** in the sidebar text area

5. **Start chatting** with your documents!

## Configuration

### Environment Variables

Create a `.env` file with the following variables:

```env
AWS_REGION=us-west-2
AWS_PROFILE=default
BEDROCK_MODEL_ARN=arn:aws:bedrock:us-west-2:121218444130:inference-profile/us.anthropic.claude-sonnet-4-20250514-v1:0
EMBEDDING_MODEL_ID=amazon.titan-embed-text-v2:0
```

### Model Configuration

The application uses:
- **LLM**: Claude Sonnet 4 via AWS Bedrock
- **Embeddings**: Amazon Titan Text Embeddings v2
- **Vector Store**: FAISS with L2 distance

## Docker Deployment

1. **Build the Docker image**:
   ```bash
   docker build -f resources/Dockerfile -t rag-chatbot .
   ```

2. **Run with Docker Compose**:
   ```bash
   docker-compose -f resources/compose.yaml up
   ```

## Project Structure

```
rag_chatbot-main/
├── src/
│   ├── chat_ui.py          # Streamlit web interface
│   ├── llm_rag.py          # Main RAG handler with Bedrock integration
│   ├── vector_store.py     # FAISS vector store implementation
│   └── conversation.py     # Conversation persistence manager
├── resources/
│   ├── requirements.txt    # Python dependencies
│   ├── Dockerfile         # Docker configuration
│   └── compose.yaml       # Docker Compose setup
├── uploaded_pdfs/         # User uploaded PDFs (gitignored)
├── vector_index/          # FAISS indices (gitignored)
└── conversation.json      # Chat history (gitignored)
```

## API Reference

### LLMRAGHandler

Main class for handling RAG operations:

```python
from src.llm_rag import LLMRAGHandler

# Initialize
llm = LLMRAGHandler()

# Add documents
llm.add_pdf_to_context("path/to/document.pdf")
llm.add_websites_to_context(["https://example.com"])

# Generate response
response = llm.generate_response("Your question here")
```

### VectorStore

Vector store operations:

```python
from src.vector_store import VectorStore

# Initialize
vs = VectorStore()

# Add documents
vs.add_document("path/to/document.pdf")

# Search
results = vs.similarity_search("query", k=5)
```

## Troubleshooting

### Common Issues

1. **AWS Credentials Error**:
   - Ensure AWS CLI is configured: `aws configure`
   - Check IAM permissions for Bedrock access
   - Verify region settings

2. **Model Access Error**:
   - Request access to Claude Sonnet in AWS Bedrock console
   - Ensure your AWS account has Bedrock permissions

3. **Memory Issues**:
   - Reduce chunk size in vector store configuration
   - Limit number of documents processed simultaneously

4. **Import Errors**:
   - Ensure all dependencies are installed: `pip install -r resources/requirements.txt`
   - Check Python version compatibility

## Contributing

1. Fork the repository
2. Create a feature branch: `git checkout -b feature-name`
3. Make your changes
4. Add tests if applicable
5. Commit your changes: `git commit -m "Add feature"`
6. Push to the branch: `git push origin feature-name`
7. Submit a pull request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- [LangChain](https://github.com/langchain-ai/langchain) for document processing
- [Streamlit](https://streamlit.io/) for the web interface
- [AWS Bedrock](https://aws.amazon.com/bedrock/) for LLM access
- [FAISS](https://github.com/facebookresearch/faiss) for vector search

## Support

For issues and questions:
- Create an issue in the GitHub repository
- Check the troubleshooting section above
- Review AWS Bedrock documentation for model-specific issues
