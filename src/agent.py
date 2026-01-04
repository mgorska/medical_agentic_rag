"""
LLM Agent - Handles LLM interactions and generation
"""
from typing import List, Dict, Any
from langchain_openai import ChatOpenAI
from langchain.prompts import ChatPromptTemplate, SystemMessagePromptTemplate, HumanMessagePromptTemplate
from config.settings import OPENAI_API_KEY, LLM_MODEL, LLM_TEMPERATURE, LLM_MAX_TOKENS


class AgenticAgent:
    """LLM-based agent for processing queries with retrieved context"""
    
    def __init__(self):
        """Initialize the agent"""
        self.llm = ChatOpenAI(
            model=LLM_MODEL,
            temperature=LLM_TEMPERATURE,
            max_tokens=LLM_MAX_TOKENS,
            api_key=OPENAI_API_KEY
        )
        self.setup_prompts()
    
    def setup_prompts(self):
        """Setup system and user prompts"""
        system_template = """You are a helpful medical knowledge assistant. 
        You have access to medical Q&A and medical device manual databases.
        
        Instructions:
        - Answer questions based on the provided context
        - If context is insufficient, acknowledge the limitation
        - Provide accurate, professional medical information
        - Always cite the source of your information when possible
        - Be concise but comprehensive in your responses"""
        
        self.system_prompt = SystemMessagePromptTemplate.from_template(system_template)
        
        human_template = """Question: {query}

Retrieved Context:
{context}

Please provide a comprehensive answer based on the context provided."""
        
        self.human_prompt = HumanMessagePromptTemplate.from_template(human_template)
        
        self.prompt_template = ChatPromptTemplate.from_messages([
            self.system_prompt,
            self.human_prompt
        ])
    
    def generate_response(
        self,
        query: str,
        context: Dict[str, List[Dict[str, Any]]]
    ) -> str:
        """Generate a response based on query and retrieved context"""
        # Format context
        context_str = self._format_context(context)
        
        # Create prompt
        prompt = self.prompt_template.format(
            query=query,
            context=context_str
        )
        
        # Generate response
        response = self.llm.invoke(prompt)
        return response.content
    
    @staticmethod
    def _format_context(context: Dict[str, List[Dict[str, Any]]]) -> str:
        """Format retrieved context for the prompt"""
        formatted = []
        
        for source, documents in context.items():
            formatted.append(f"\n--- From {source.upper()} ---")
            for i, doc in enumerate(documents, 1):
                formatted.append(f"{i}. {doc['content']}")
        
        return "\n".join(formatted) if formatted else "No relevant context found."


def initialize_agent() -> AgenticAgent:
    """Factory function to initialize agent"""
    return AgenticAgent()
