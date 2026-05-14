import os
import logging
from typing import Annotated, TypedDict, List, Literal
from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages
from typing import List, Annotated, TypedDict, Optional
from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages

# --- 👤 USER IDENTITY ---
# This matches your USER_ID for memory retrieval consistency
USER_ID = "Admin_123"

# --- 🔑 TEAM KEY VAULT (Gemini Rotation) ---
_RAW_KEYS = [
    "AIzaSyDodnerem69Gzbnx5zi9kGJLd2DmnRcca4",
    "AIzaSyDUZ62Yhm7_TAtZ-8Q2NEthWTsEZCq-mXk",
    "AIzaSyBWWl0xVaADTx7pFhTUxY7dNtVa-0SFkUo",
    "AIzaSyD1Fn5tjSbw1XNpKwe8Ns5Uncsgk7pfMys",
    "AIzaSyBU0PClUHRiXXj7vA6w5SAmto-Jke03hBw",
    "AIzaSyBcrhxJReUBywmvwksH5DmIHdB-3_u28QM"
]

GEMINI_KEYS = [k.strip() for k in _RAW_KEYS if k.strip()]
# Global tracker for key rotation in nodes.py
current_key_index = 0  

# --- 🏗️ INFRASTRUCTURE CONFIG ---
QDRANT_URL = "http://127.0.0.1:6333"
OLLAMA_BASE_URL = "http://127.0.0.1:11434"
MONGO_URI = "mongodb://localhost:27017"

# --- 📂 COLLECTION NAMES ---
# --- config.py ---
REPO_COLLECTION = "robin_knowledge"  # Your Code
BOOK_COLLECTION = "robin_literature" # New: Your Books/Papers
MEM_COLLECTION = "robin_memories"    # Your personal facts

# --- 🧠 STATE DEFINITION ---
class RobinState(TypedDict, total=False):
    """
    Robin 2.0 Global State

    Fields:

    messages:
        Conversation history (auto-appended by LangGraph)

    context:
        RAG retrieved context (repo, book, memory, specialist)

    model_choice:
        Selected in chat_loop:
            "1" → Local Llama3
            "2" → Gemini

    choice:
        Router decision:
            repo_search
            book_search
            personal_search
            specialist
            oracle

    reasoning:
        Query rewritten by query_rewriter

    target_node:
        Optional routing override

    """

    # conversation history
    messages: Annotated[List[BaseMessage], add_messages]

    # RAG context
    context: Optional[str]

    # model selector from chat_loop
    model_choice: Optional[str]

    # router decision
    choice: Optional[str]

    # rewritten query
    reasoning: Optional[str]

    # optional override routing
    target_node: Optional[str]

MEMORY_CONFIG = {
    "version": "v1.1",

    "vector_store": {
        "provider": "qdrant",
        "config": {
            "url": QDRANT_URL,  # example: http://localhost:6333
            "collection_name": MEM_COLLECTION,
            "embedding_model_dims": 768,
        }
    },

    "embedder": {
        "provider": "ollama",
        "config": {
            "model": "nomic-embed-text",
            "ollama_base_url": OLLAMA_BASE_URL
        }
    },

    "llm": {
        "provider": "ollama",
        "config": {
            "model": "llama3.1:8b",
            "ollama_base_url": OLLAMA_BASE_URL,
            "temperature": 0
        }
    },

    # "graph_store": {
    #     "provider": "neo4j",
    #     "config": {
    #         "url": "bolt://localhost:7687",
    #         "username": "neo4j",
    #         "password": "password"
    #     }
    # }
}