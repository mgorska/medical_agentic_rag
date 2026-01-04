"""
Vector Store Management - ChromaDB with OpenAI embeddings (ephemeral mode)
"""
import chromadb
from typing import List, Dict, Any, Optional
from langchain_openai import OpenAIEmbeddings
from config.settings import OPENAI_API_KEY


class VectorStoreManager:
    """Manages ChromaDB vector store operations with OpenAI embeddings"""
    
    def __init__(self):
        """Initialize the vector store manager with ephemeral client"""
        # Use ephemeral client to avoid SQLite version issues
        self.client = chromadb.EphemeralClient()
        self.embeddings = OpenAIEmbeddings(api_key=OPENAI_API_KEY)
        self.collections = {}
    
    def create_or_get_collection(self, collection_name: str) -> Any:
        """Create or retrieve a collection"""
        if collection_name not in self.collections:
            self.collections[collection_name] = self.client.get_or_create_collection(
                name=collection_name,
                metadata={"hnsw:space": "cosine"}
            )
        return self.collections[collection_name]
    
    def add_documents(
        self,
        collection_name: str,
        documents: List[str],
        metadatas: Optional[List[Dict[str, Any]]] = None,
        ids: Optional[List[str]] = None
    ) -> None:
        """Add documents to a collection"""
        collection = self.create_or_get_collection(collection_name)
        
        if ids is None:
            ids = [str(i) for i in range(len(documents))]
        
        # Generate embeddings using OpenAI
        embeddings = self.embeddings.embed_documents(documents)
        
        # Add to collection
        collection.add(
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas or [{}] * len(documents),
            ids=ids
        )
    
    def search(
        self,
        collection_name: str,
        query: str,
        top_k: int = 5
    ) -> Dict[str, Any]:
        """Search for similar documents"""
        collection = self.create_or_get_collection(collection_name)
        
        # Generate query embedding using OpenAI
        query_embedding = self.embeddings.embed_query(query)
        
        # Query collection
        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k
        )
        
        return results
    
    def get_collection_stats(self, collection_name: str) -> Dict[str, Any]:
        """Get statistics about a collection"""
        collection = self.create_or_get_collection(collection_name)
        return {
            "count": collection.count(),
            "name": collection.name
        }


def initialize_vector_store() -> VectorStoreManager:
    """Factory function to initialize vector store"""
    return VectorStoreManager()
