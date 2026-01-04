"""
Main Entry Point - RAG System
"""
# Fix SQLite version issue - MUST be before any other imports
import sys
try:
    __import__('pysqlite3')
    sys.modules['sqlite3'] = sys.modules.pop('pysqlite3')
except ImportError:
    pass

import os
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent))

from src.setup import setup_vector_stores
from src.graph import run_rag_pipeline


def main():
    """Main function - Interactive RAG Q&A"""
    
    # Check if data files exist
    qa_file = "data/medical_q_n_a.csv"
    device_file = "data/medical_device_manuals_dataset.csv"
    
    # Setup vector stores if data files exist
    if os.path.exists(qa_file) and os.path.exists(device_file):
        print("📦 Setting up vector stores...")
        setup_vector_stores(qa_file, device_file)
        print("✅ Data ingestion completed successfully.")
    else:
        print("⚠️  Data files not found. Skipping setup.")
        print(f"   Expected: {qa_file}")
        print(f"   Expected: {device_file}")
    
    print("\n" + "="*60)
    print("🤖 Medical RAG Assistant - Interactive Mode")
    print("="*60)
    print("\nType your medical questions below.")
    print("Commands: 'exit' or 'quit' to stop, 'help' for examples\n")
    
    # Interactive loop
    while True:
        try:
            # Get user input
            query = input("\n💬 Your question: ").strip()
            
            # Handle commands
            if not query:
                continue
            
            if query.lower() in ['exit', 'quit', 'q']:
                print("\n👋 Goodbye! Stay healthy!")
                break
            
            if query.lower() == 'help':
                print("\n📚 Example questions:")
                print("  • What is the treatment for diabetes?")
                print("  • Tell me about cardiac monitoring devices")
                print("  • What are common side effects of antibiotics?")
                print("  • Recent developments in COVID-19 treatment")
                continue
            
            # Process query
            print("\n🔄 Processing your question...\n")
            result = run_rag_pipeline(query)
            
            # Show process log
            print("📋 Process Log:")
            for msg in result.get("messages", []):
                print(f"  {msg}")
            
            # Show response
            print(f"\n🤖 Answer:\n")
            print(f"{result.get('response', 'No response generated')}")
            print("\n" + "-"*60)
            
        except KeyboardInterrupt:
            print("\n\n👋 Interrupted. Goodbye!")
            break
        except Exception as e:
            print(f"\n❌ Error: {str(e)}")
            print("Please try again or type 'exit' to quit.")


if __name__ == "__main__":
    main()
