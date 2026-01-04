"""
Graph Visualization Script - Generate workflow diagram
"""
from typing import Dict, Any, Literal
from langgraph.graph import StateGraph, END


def create_simple_graph_for_visualization():
    """Create a simplified version of the graph just for visualization"""
    
    workflow = StateGraph(dict)
    
    # Define dummy nodes
    def router(state): return state
    def retrieve(state): return state
    def web_search_primary(state): return state
    def generate(state): return state
    def check_completeness(state): return state
    def web_search_fallback(state): return state
    def final_generate(state): return state
    
    # Add nodes
    workflow.add_node("router", router)
    workflow.add_node("retrieve", retrieve)
    workflow.add_node("web_search_primary", web_search_primary)
    workflow.add_node("generate", generate)
    workflow.add_node("check_completeness", check_completeness)
    workflow.add_node("web_search_fallback", web_search_fallback)
    workflow.add_node("final_generate", final_generate)
    
    # Routing functions
    def route_after_router(state: Dict[str, Any]) -> Literal["retrieve", "web_search_primary"]:
        return "retrieve"
    
    def route_after_completeness(state: Dict[str, Any]) -> Literal["web_search_fallback", "end"]:
        return "end"
    
    # Add edges
    workflow.set_entry_point("router")
    
    workflow.add_conditional_edges(
        "router",
        route_after_router,
        {
            "retrieve": "retrieve",
            "web_search_primary": "web_search_primary"
        }
    )
    
    workflow.add_edge("retrieve", "generate")
    workflow.add_edge("web_search_primary", "generate")
    workflow.add_edge("generate", "check_completeness")
    
    workflow.add_conditional_edges(
        "check_completeness",
        route_after_completeness,
        {
            "web_search_fallback": "web_search_fallback",
            "end": END
        }
    )
    
    workflow.add_edge("web_search_fallback", "final_generate")
    workflow.add_edge("final_generate", END)
    
    return workflow.compile()


def visualize_graph():
    """Create and save graph visualization"""
    
    print("🎨 Creating graph visualization...")
    
    # Create the graph
    graph = create_simple_graph_for_visualization()
    
    # Generate visualization
    try:
        graph_image = graph.get_graph().draw_mermaid_png()
        
        # Save to file
        output_file = "rag_workflow.png"
        with open(output_file, "wb") as f:
            f.write(graph_image)
        
        print(f"✅ Graph visualization saved to: {output_file}")
        import os
        print(f"📍 Full path: {os.path.abspath(output_file)}")
        
    except Exception as e:
        print(f"❌ Error creating visualization: {str(e)}")
        print("\nNote: This requires additional dependencies.")
        print("Try: pip install pygraphviz or pip install pydot")


if __name__ == "__main__":
    visualize_graph()
