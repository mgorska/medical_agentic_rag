"""
Retrieval System - LangChain-based retrieval with ChromaDB
"""
from typing import List, Dict, Any
from langchain_openai import ChatOpenAI
from src.vector_store import initialize_vector_store
from config.settings import (
    OPENAI_API_KEY,
    TOP_K_RETRIEVAL,
    LLM_MODEL,
    LLM_TEMPERATURE
)


class RAGRetriever:
    """Handles retrieval augmented generation operations"""
    
    def __init__(self):
        """Initialize the RAG retriever"""
        self.vector_store = initialize_vector_store()
        self.llm = ChatOpenAI(
            model=LLM_MODEL,
            temperature=LLM_TEMPERATURE,
            api_key=OPENAI_API_KEY
        )
    
    def retrieve_documents(
        self,
        query: str,
        collection_name: str,
        k: int = TOP_K_RETRIEVAL
    ) -> List[Dict[str, Any]]:
        """Retrieve relevant documents from a collection"""
        results = self.vector_store.search(
            collection_name=collection_name,
            query=query,
            top_k=k
        )
        
        # Format results from ChromaDB
        formatted = []
        if results and results.get("documents"):
            for i, doc in enumerate(results["documents"][0]):
                metadata = results["metadatas"][0][i] if results.get("metadatas") else {}
                distance = results["distances"][0][i] if results.get("distances") else 0
                formatted.append({
                    "content": doc,
                    "metadata": metadata,
                    "score": 1 - (distance / 2)  # Convert distance to similarity
                })
        
        return formatted
    
    def retrieve_from_multiple_sources(
        self,
        query: str,
        collection_names: List[str],
        k: int = TOP_K_RETRIEVAL
    ) -> Dict[str, List[Dict[str, Any]]]:
        """Retrieve documents from multiple collections"""
        results = {}
        
        for collection_name in collection_names:
            results[collection_name] = self.retrieve_documents(query, collection_name, k)
        
        return results


def initialize_retriever() -> RAGRetriever:
    """Factory function to initialize RAG retriever"""
    return RAGRetriever()
