"""
LangGraph Workflow - Multi-Hop Agentic RAG pipeline with Web Search
"""
from typing import Dict, Any, List, Literal
from langgraph.graph import StateGraph, END
from src.retriever import initialize_retriever
from src.agent import initialize_agent
from config.settings import COLLECTIONS, SERPER_API_KEY
from langchain_openai import ChatOpenAI
from config.settings import OPENAI_API_KEY, LLM_MODEL

# Optional web search import
try:
    from langchain_community.utilities import GoogleSerperAPIWrapper
    WEB_SEARCH_AVAILABLE = True
except ImportError:
    WEB_SEARCH_AVAILABLE = False
    GoogleSerperAPIWrapper = None


def create_rag_graph():
    """Create the Multi-Hop LangGraph workflow for RAG with Web Search"""
    
    # Initialize components
    retriever = initialize_retriever()
    agent = initialize_agent()
    router_llm = ChatOpenAI(model=LLM_MODEL, temperature=0, api_key=OPENAI_API_KEY)
    web_search = GoogleSerperAPIWrapper(serper_api_key=SERPER_API_KEY) if (WEB_SEARCH_AVAILABLE and SERPER_API_KEY) else None
    
    # ===== ROUTER NODE =====
    def router_node(state: Dict[str, Any]) -> Dict[str, Any]:
        """Route query to appropriate collection(s) or web search"""
        query = state.get("query", "")
        state["messages"].append(f"🔀 Routing query: {query}")
        
        router_prompt = f"""You are a routing agent. Decide where to search for information.

Query: "{query}"

Options:
- medical_qa: For general medical questions, symptoms, treatments, diseases in our database
- medical_device: For medical devices, equipment, manuals, specifications in our database
- both: If query needs both local sources
- web: If query is about recent events, news, or information likely not in our local database

Respond ONLY with: medical_qa, medical_device, both, or web"""
        
        decision = router_llm.invoke(router_prompt).content.strip().lower()
        state["router_decision"] = decision
        state["messages"].append(f"📍 Router decision: {decision}")
        
        return state
    
    # ===== RETRIEVE NODE =====
    def retrieve_node(state: Dict[str, Any]) -> Dict[str, Any]:
        """Retrieve documents from local collections"""
        query = state.get("query", "")
        decision = state.get("router_decision", "both")
        
        state["messages"].append(f"🔍 Retrieving from local collections...")
        
        # Determine which collections to query
        if decision == "medical_qa":
            collections = [COLLECTIONS["medical_qa"]]
        elif decision == "medical_device":
            collections = [COLLECTIONS["medical_device"]]
        else:
            collections = list(COLLECTIONS.values())
        
        # Retrieve documents
        retrieved = retriever.retrieve_from_multiple_sources(
            query=query,
            collection_names=collections
        )
        
        state["retrieved_context"] = retrieved
        total_docs = sum(len(docs) for docs in retrieved.values())
        state["messages"].append(f"📚 Retrieved {total_docs} documents")
        
        return state
    
    # ===== WEB SEARCH NODE (Primary) =====
    def web_search_primary_node(state: Dict[str, Any]) -> Dict[str, Any]:
        """Perform primary web search when router decides"""
        query = state.get("query", "")
        
        state["messages"].append("🌐 Performing web search (primary)...")
        
        if not web_search:
            state["messages"].append("⚠️ Web search not configured (missing SERPER_API_KEY)")
            state["web_results"] = "Web search unavailable"
            state["retrieved_context"] = {}
            return state
        
        try:
            search_results = web_search.run(query)
            state["web_results"] = search_results
            
            state["retrieved_context"] = {
                "web_search": [{
                    "content": search_results,
                    "metadata": {"source": "web"},
                    "score": 1.0
                }]
            }
            
            state["messages"].append(f"✅ Web search completed")
        except Exception as e:
            state["messages"].append(f"⚠️ Web search failed: {str(e)}")
            state["web_results"] = f"Search error: {str(e)}"
            state["retrieved_context"] = {}
        
        return state
    
    # ===== GENERATE NODE =====
    def generate_node(state: Dict[str, Any]) -> Dict[str, Any]:
        """Generate response based on retrieved context"""
        query = state.get("query", "")
        context = state.get("retrieved_context", {})
        
        state["messages"].append("🤖 Generating response...")
        
        response = agent.generate_response(query, context)
        state["response"] = response
        state["messages"].append("✅ Response generated")
        
        return state
    
    # ===== COMPLETENESS CHECK NODE =====
    def check_completeness_node(state: Dict[str, Any]) -> Dict[str, Any]:
        """Check if the generated response is complete"""
        query = state.get("query", "")
        response = state.get("response", "")
        
        state["messages"].append("🔍 Checking answer completeness...")
        
        completeness_prompt = f"""Is this answer complete and sufficient for the question?

Question: {query}
Answer: {response}

Consider:
- Does it fully address the question?
- Are there obvious gaps or missing information?
- Would additional web search help?

Answer ONLY: Complete or Incomplete"""
        
        completeness = router_llm.invoke(completeness_prompt).content.strip()
        state["is_complete"] = completeness
        state["messages"].append(f"📊 Completeness: {completeness}")
        
        return state
    
    # ===== WEB SEARCH NODE (Fallback) =====
    def web_search_fallback_node(state: Dict[str, Any]) -> Dict[str, Any]:
        """Perform web search when answer is incomplete"""
        query = state.get("query", "")
        
        state["messages"].append("🌐 Performing web search (fallback)...")
        
        if not web_search:
            state["messages"].append("⚠️ Web search not configured (missing SERPER_API_KEY)")
            state["web_results"] = "Web search unavailable"
            return state
        
        try:
            search_results = web_search.run(query)
            state["web_results"] = search_results
            
            # Add web results to existing context
            if "retrieved_context" not in state:
                state["retrieved_context"] = {}
            
            state["retrieved_context"]["web_search"] = [{
                "content": search_results,
                "metadata": {"source": "web"},
                "score": 1.0
            }]
            
            state["messages"].append(f"✅ Web search completed")
        except Exception as e:
            state["messages"].append(f"⚠️ Web search failed: {str(e)}")
            state["web_results"] = f"Search error: {str(e)}"
        
        return state
    
    # ===== FINAL GENERATE NODE (after web search) =====
    def final_generate_node(state: Dict[str, Any]) -> Dict[str, Any]:
        """Generate final response including web search results"""
        query = state.get("query", "")
        context = state.get("retrieved_context", {})
        
        state["messages"].append("🤖 Generating final response with additional web results...")
        
        response = agent.generate_response(query, context)
        state["response"] = response
        state["messages"].append("✅ Final response generated")
        
        return state
    
    # ===== CONDITIONAL ROUTING FUNCTIONS =====
    def route_after_router(state: Dict[str, Any]) -> Literal["retrieve", "web_search_primary"]:
        """Route to local retrieval or web search based on router decision"""
        decision = state.get("router_decision", "both")
        
        if decision == "web":
            return "web_search_primary"
        else:
            return "retrieve"
    
    def route_after_completeness(state: Dict[str, Any]) -> Literal["web_search_fallback", "end"]:
        """Decide whether to do web search if answer is incomplete"""
        is_complete = state.get("is_complete", "Complete")
        router_decision = state.get("router_decision", "")
        
        # Only do fallback web search if answer is incomplete and we didn't already use web
        if is_complete.lower() == "incomplete" and router_decision != "web" and web_search:
            return "web_search_fallback"
        else:
            return "end"
    
    # ===== BUILD GRAPH =====
    workflow = StateGraph(dict)
    
    # Add nodes
    workflow.add_node("router", router_node)
    workflow.add_node("retrieve", retrieve_node)
    workflow.add_node("web_search_primary", web_search_primary_node)
    workflow.add_node("generate", generate_node)
    workflow.add_node("check_completeness", check_completeness_node)
    workflow.add_node("web_search_fallback", web_search_fallback_node)
    workflow.add_node("final_generate", final_generate_node)
    
    # Add edges
    workflow.set_entry_point("router")
    
    # Route to retrieve or web search based on router decision
    workflow.add_conditional_edges(
        "router",
        route_after_router,
        {
            "retrieve": "retrieve",
            "web_search_primary": "web_search_primary"
        }
    )
    
    # Both retrieve and web_search_primary go to generate
    workflow.add_edge("retrieve", "generate")
    workflow.add_edge("web_search_primary", "generate")
    
    # After generation, check completeness
    workflow.add_edge("generate", "check_completeness")
    
    # Conditional routing after completeness check
    workflow.add_conditional_edges(
        "check_completeness",
        route_after_completeness,
        {
            "web_search_fallback": "web_search_fallback",
            "end": END
        }
    )
    
    # After fallback web search, generate final response
    workflow.add_edge("web_search_fallback", "final_generate")
    workflow.add_edge("final_generate", END)
    
    # Compile the graph
    app = workflow.compile()
    
    return app


def run_rag_pipeline(query: str, recursion_limit: int = 20) -> Dict[str, Any]:
    """Run the simplified RAG pipeline with single completeness check
    
    Args:
        query: User query
        recursion_limit: Maximum graph execution steps (default: 20)
    
    Returns:
        Dictionary with response, messages, and metadata
    """
    
    # Create graph
    graph = create_rag_graph()
    
    # Initialize state
    state = {
        "query": query,
        "retrieved_context": {},
        "response": "",
        "messages": [],
        "router_decision": "",
        "is_complete": "",
        "web_results": ""
    }
    
    # Execute with recursion limit
    result = graph.invoke(state, {"recursion_limit": recursion_limit})
    
    return result
