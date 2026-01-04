"""
Setup and Initialization - Data ingestion and vector store setup
"""
from src.vector_store import initialize_vector_store
from src.data_loader import load_and_prepare_data
from config.settings import COLLECTIONS


def setup_vector_stores(
    qa_filepath: str,
    device_filepath: str
) -> None:
    """Setup vector stores with data"""
    
    print("Initializing vector store...")
    vs_manager = initialize_vector_store()
    
    print("Loading and preparing data...")
    (qa_docs, qa_meta), (device_docs, device_meta) = load_and_prepare_data(
        qa_filepath,
        device_filepath
    )
    
    print(f"Loaded {len(qa_docs)} Q&A documents")
    print(f"Loaded {len(device_docs)} device manual documents")
    
    # Ingest data
    print(f"Ingesting Q&A documents into {COLLECTIONS['medical_qa']}...")
    vs_manager.add_documents(
        collection_name=COLLECTIONS['medical_qa'],
        documents=qa_docs,
        metadatas=qa_meta,
        ids=[f"qa_{i}" for i in range(len(qa_docs))]
    )
    
    print(f"Ingesting device documents into {COLLECTIONS['medical_device']}...")
    vs_manager.add_documents(
        collection_name=COLLECTIONS['medical_device'],
        documents=device_docs,
        metadatas=device_meta,
        ids=[f"device_{i}" for i in range(len(device_docs))]
    )
    
    # Print stats
    qa_stats = vs_manager.get_collection_stats(COLLECTIONS['medical_qa'])
    device_stats = vs_manager.get_collection_stats(COLLECTIONS['medical_device'])
    
    print(f"\n✅ Setup complete!")
    print(f"Q&A Collection: {qa_stats['count']} documents")
    print(f"Device Collection: {device_stats['count']} documents")
