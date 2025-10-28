# Next Level Education RAG Assistant

A smart conversational assistant for nextleveled.com built with LlamaIndex and OpenAI models. This assistant provides information about courses, blog content, and company information exclusively from nextleveled.com.

## Features

- **Single Intelligent Agent**: One agent handles all types of queries (courses, blog, company info)
- **Domain-Specific**: Only uses content from nextleveled.com
- **Conversational Memory**: Maintains context across conversation turns
- **Rich Metadata**: Leverages structured JSON data with keywords, topics, and URLs
- **Workflow Management**: Uses LlamaIndex workflows for session management
- **REST API**: FastAPI-based API for integration
- **Source Citations**: Always cites sources with URLs when possible

## Architecture

```
nle-rag/
├── src/
│   ├── data_processing/     # JSON data loading and conversion
│   ├── indexing/           # Vector store and indexing
│   ├── workflows/          # LlamaIndex workflows for sessions
│   ├── agents/             # Single RAG agent
│   └── api/                # FastAPI REST API
├── config/                 # Configuration and prompts
├── data/                   # Your existing JSON data
└── main.py                 # Main application script
```

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Set Environment Variables

Copy `env.example` to `.env` and configure:

```bash
cp env.example .env
# Edit .env with your OpenAI API key
```

Required environment variables:

- `OPENAI_API_KEY`: Your OpenAI API key
- `OPENAI_MODEL`: Model to use (default: gpt-4o-mini)
- `OPENAI_EMBEDDING_MODEL`: Embedding model (default: text-embedding-3-small)

### 3. Run the Application

**🚀 Start the RAG Server (Recommended):**

```bash
python server.py
```

This starts a FastAPI server on `http://localhost:8000` that can be connected to a frontend.

**Interactive Terminal Mode:**

```bash
python main.py
```

**Alternative API Server:**

```bash
python -m src.api.simple_api
```

### 4. Test the Server

Run the test script to verify everything works:

```bash
python test_server.py
```

### 5. Connect Frontend

Open `frontend_example.html` in your browser to see a working chat interface, or integrate with your own frontend using the API endpoints.

## Usage

### Interactive Mode

```bash
python main.py
```

Example conversation:

```
You: What courses do you offer?
Assistant: Next Level Education offers several SAFE Act continuing education courses...

You: Tell me about your blog content
Assistant: Our blog covers industry trends, MLO tips, regulatory updates...

You: Who are the founders?
Assistant: Next Level Education was founded by J.R. Huber and Debbie Gadberry...
```

### API Usage

**Chat Endpoint:**

```bash
curl -X POST "http://localhost:8000/chat" \
  -H "Content-Type: application/json" \
  -d '{"message": "What courses do you offer?"}'
```

**Health Check:**

```bash
curl "http://localhost:8000/health"
```

**Statistics:**

```bash
curl "http://localhost:8000/stats"
```

## Data Structure

The system works with your existing JSON data structure:

- **Posts** (`data/posts/`): Blog posts with rich metadata
- **Products** (`data/products/`): Course offerings and educational products
- **Site Pages** (`data/site/`): Static pages like About Us, FAQ, etc.

Each JSON file contains:

- Content and metadata
- Source URL validation
- Keywords and topics
- Document type classification

## Configuration

### Settings (`config/settings.py`)

- **Chunking**: `CHUNK_SIZE=1024`, `CHUNK_OVERLAP=200`
- **Retrieval**: `SIMILARITY_TOP_K=5`
- **Sessions**: `MAX_CONVERSATION_TURNS=10`, `SESSION_TIMEOUT_MINUTES=30`
- **Domain**: `ALLOWED_DOMAIN=nextleveled.com`

### Prompts (`config/prompts.py`)

Customizable system prompts and error messages for the assistant.

## Key Components

### 1. Single RAG Agent (`src/agents/rag_agent.py`)

- Uses ReActAgent from LlamaIndex
- Has specialized tools for different content types
- Automatically filters by domain
- Maintains conversation context

### 2. Workflow Management (`src/workflows/chat_workflow.py`)

- Manages chat sessions
- Handles conversation memory
- Automatic session cleanup
- Statistics tracking

### 3. Vector Indexing (`src/indexing/vector_store.py`)

- ChromaDB for vector storage
- OpenAI embeddings
- Domain validation
- Index persistence

### 4. Data Processing (`src/data_processing/`)

- JSON file loading
- Document conversion to LlamaIndex format
- Metadata extraction and validation

## API Endpoints

- `GET /`: Root endpoint with basic info
- `GET /health`: Health check
- `POST /chat`: Main chat endpoint
- `GET /session/{session_id}`: Get session information
- `GET /stats`: System statistics
- `POST /rebuild-index`: Rebuild vector index

## Development

### Project Structure

The project follows a modular structure:

1. **Data Processing**: Load and convert JSON data
2. **Indexing**: Build and manage vector indices
3. **Agents**: Single intelligent RAG agent
4. **Workflows**: Session and conversation management
5. **API**: REST API for integration

### Adding New Features

1. **New Content Types**: Add to `document_converter.py`
2. **New Tools**: Add to `rag_agent.py` `_create_tools()`
3. **New Endpoints**: Add to `chat_api.py`
4. **New Prompts**: Update `prompts.py`

## Troubleshooting

### Common Issues

1. **OpenAI API Key**: Ensure `OPENAI_API_KEY` is set
2. **Data Directory**: Check that `data/` directory exists with JSON files
3. **Memory Issues**: Reduce `CHUNK_SIZE` or `SIMILARITY_TOP_K`
4. **Index Issues**: Delete `indices/` and `chroma_db/` to rebuild

### Logs

The application logs important events:

- Data loading and conversion
- Index building
- Query processing
- Session management

## Production Deployment

### Environment Variables

Set production environment variables:

- `API_DEBUG=false`
- `API_HOST=0.0.0.0`
- `API_PORT=8000`

### Docker (Optional)

Create a `Dockerfile`:

```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .
CMD ["python", "-m", "src.api.chat_api"]
```

## License

This project is for Next Level Education internal use.

## Support

For issues or questions, check the logs and ensure all environment variables are properly configured.
