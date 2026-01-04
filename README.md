
# Agentic RAG System

A production-ready Retrieval-Augmented Generation (RAG) system using LangGraph for orchestration and LangChain for retrieval.

## Project Structure

```
agentic_rag/
├── src/                    # Source code
│   ├── __init__.py
│   ├── vector_store.py    # ChromaDB management
│   ├── data_loader.py     # Data loading and preprocessing
│   ├── retriever.py       # LangChain retrieval operations
│   ├── agent.py           # LLM agent for generation
│   ├── graph.py           # LangGraph workflow orchestration
│   └── setup.py           # Setup and initialization
├── config/
│   └── settings.py        # Configuration settings
├── data/                  # Data directory (CSV files)
├── chroma_db/             # Vector store persistence
├── main.py                # Entry point
├── requirements.txt       # Dependencies
├── .env.example           # Environment variables template
└── README.md              # This file
```

## Architecture

### Components

1. **Vector Store** (`vector_store.py`)
   - Manages ChromaDB operations
   - Handles document embedding and storage
   - Provides search functionality

2. **Data Loader** (`data_loader.py`)
   - Loads medical Q&A dataset
   - Loads medical device manuals dataset
   - Preprocesses and combines text fields

3. **Retriever** (`retriever.py`)
   - LangChain-based retrieval system
   - Multi-source retrieval capabilities
   - Returns formatted context

4. **Agent** (`agent.py`)
   - LLM-based generation using GPT-3.5
   - System and user prompt templates
   - Context-aware response generation

5. **Graph** (`graph.py`)
   - LangGraph workflow orchestration
   - Two-node pipeline: Retrieve → Generate
   - Manages execution flow and state

## Setup

### Prerequisites
- Python 3.8+
- OpenAI API key
- Serper API key (optional)

### Installation

1. **Clone and navigate to project:**
```bash
cd /home/magdalena/Repo/agents_repos/agentic_rag
```

2. **Create virtual environment:**
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies:**
```bash
pip install -r requirements.txt
```

4. **Configure environment:**
```bash
cp .env.example .env
# Edit .env with your API keys
```

5. **Add data files:**
```bash
# Place these files in the data/ directory:
# - medical_q_n_a.csv
# - medical_device_manuals_dataset.csv
```

## Usage

### Run the RAG Pipeline

```bash
python main.py
```

### Query Programmatically

```python
from src.graph import run_rag_pipeline

query = "What is the treatment for diabetes?"
result = run_rag_pipeline(query)

print(f"Query: {query}")
print(f"Response: {result['response']}")
print(f"Process: {result['messages']}")
```

### Manual Setup

```python
from src.setup import setup_vector_stores

# Initialize vector stores with data
setup_vector_stores(
    "data/medical_q_n_a.csv",
    "data/medical_device_manuals_dataset.csv"
)
```

## Configuration

Edit `config/settings.py` to customize:

- **LLM Settings**: Model, temperature, max tokens
- **Retrieval Settings**: Top-K results, similarity threshold
- **Vector Store**: Database path, embedding model
- **Data Settings**: Sample size, random state
- **Collections**: Collection names for different data sources

## Workflow

```
┌─────────────────────────────────────────────────────────┐
│                     User Query                          │
└────────────────────┬────────────────────────────────────┘
                     │
                     ▼
          ┌──────────────────────────┐
          │  Retrieve Documents      │
          │  (From Vector Store)     │
          └────────┬─────────────────┘
                   │
                   ▼
          ┌──────────────────────────┐
          │  Generate Response       │
          │  (LLM with Context)      │
          └────────┬─────────────────┘
                   │
                   ▼
          ┌──────────────────────────┐
          │  Formatted Response      │
          └──────────────────────────┘
```

## Performance Considerations

- **Embedding Model**: Uses lightweight `all-MiniLM-L6-v2` for fast embeddings
- **Vector Store**: ChromaDB with HNSW for fast similarity search
- **Batch Processing**: Supports bulk document ingestion
- **Caching**: Vector store persists in `chroma_db/` directory

## Best Practices

1. **Environment Variables**: Always use `.env` for sensitive information
2. **Scaling**: For large datasets, consider sharding collections
3. **Prompt Engineering**: Customize system prompts in `agent.py`
4. **Monitoring**: Enable logging for production deployments
5. **Testing**: Validate retrieval quality before deployment

## Troubleshooting

### Import Errors
```bash
pip install -r requirements.txt
export PYTHONPATH="${PYTHONPATH}:$(pwd)"
```

### API Key Issues
- Verify `.env` file is in project root
- Check API key format and validity
- Ensure API has proper permissions

### Vector Store Issues
- Delete `chroma_db/` directory to reset
- Verify data files are in correct format
- Check file paths are accessible

## Extending the System

### Add New Data Sources
1. Create loader in `data_loader.py`
2. Add collection to `config/settings.py`
3. Update `setup.py` to ingest new data
4. System automatically retrieves from all collections

### Custom Prompts
Edit `agent.py` to modify system and user prompts for specific use cases.

### Different Retrieval Strategies
- Modify `retriever.py` to implement custom ranking
- Add re-ranking or cross-encoder models
- Implement hybrid search (BM25 + semantic)

## License

Proprietary - Medical RAG System

## Support

For issues or questions, refer to the troubleshooting section or contact the development team.
=======
# medical_agentic_rag

