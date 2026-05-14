"""
============================================================
ROBIN 2.0 NODE ARCHITECTURE (FINAL PRODUCTION VERSION)
============================================================

MODEL FLOW BASED ON USER SELECTION (chat_loop):

model_choice = "1"
    → Oracle uses LOCAL Llama3.1

model_choice = "2"
    → Oracle uses Gemini primary
    → fallback = LOCAL Llama3.1

Router always uses:
    → Qwen2.5 (best routing accuracy)

Query Rewriter always uses:
    → Qwen2.5

Specialist always uses:
    → Qwen MCP agent

============================================================
"""

import logging

from langchain_ollama import ChatOllama
from langchain_google_genai import ChatGoogleGenerativeAI

from langchain_core.messages import SystemMessage, AIMessage
from langchain_core.prompts import ChatPromptTemplate

from langchain_core.output_parsers import JsonOutputParser, StrOutputParser

from database import repo_vault, book_vault
from memory_engine import search_memory, add_to_memory

from prompts import get_combined_prompt

from config import GEMINI_KEYS, RobinState, OLLAMA_BASE_URL

from mcp_bridge import call_mcp_agent


# ============================================================
# LOGGING CONFIG
# ============================================================

logging.getLogger("httpx").setLevel(logging.WARNING)


# ============================================================
# MODEL CONFIGURATION
# ============================================================

# Router model (BEST for routing)
router_llm = ChatOllama(
    model="llama3",
    temperature=0,
    num_predict=128,
    base_url=OLLAMA_BASE_URL
)

# Rewrite model (BEST for query optimization)
rewrite_llm = ChatOllama(
    model="llama3",
    temperature=0,
    num_predict=256,
    base_url=OLLAMA_BASE_URL
)

# Local Oracle fallback model
local_oracle_llm = ChatOllama(
    model="llama3",
    temperature=0.3,
    num_predict=1024,
    base_url=OLLAMA_BASE_URL
)


# ============================================================
# GEMINI ROTATION
# ============================================================

current_key_index = 0


def get_current_gemini():

    global current_key_index

    idx = current_key_index % len(GEMINI_KEYS)

    api_key = GEMINI_KEYS[idx]

    print(f"🔑 [ORACLE → GEMINI] Using key #{idx+1}")

    return ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        google_api_key=api_key,
        temperature=0.2,
        request_timeout=15
    )


# ============================================================
# ROUTER NODE
# ============================================================
def query_rewriter(state):
    user_input = state["messages"][-1].content

    print("🔄 [REWRITE]")

    chain = REWRITE_PROMPT | rewrite_llm | StrOutputParser()

    better_query = chain.invoke({
        "messages": state["messages"][:-1],
        "input": user_input
    })

    return {"reasoning": better_query.strip()}
def router(state: RobinState):

    user_input = state["messages"][-1].content.lower()

    if any(word in user_input for word in ["repo", "repository", "code", "project", "github"]):
        print("⚡ Forced → REPO SEARCH")
        return {"choice": "repo_search"}

    system_prompt = """

    You are Robin's Dispatcher.
    If user asks about:
    - repository
    - code
    - github
    - project
    ALWAYS choose:
    {"choice":"repo_search"}
    Otherwise choose one:
    repo_search, book_search, personal_search, specialist, oracle
    Output ONLY JSON.
    """

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("user", "{input}")
    ])

    chain = prompt | router_llm | JsonOutputParser()

    try:
        result = chain.invoke({
            "input": user_input
        })

        choice = result.get("choice", "oracle")

        print(f"🧠 [ROUTER] {choice}")

        return {"choice": choice}

    except Exception as e:
        print(f"⚠️ Router fallback: {e}")
        return {"choice": "oracle"}

REWRITE_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "Rewrite the user query for better vector search. Return only the improved query."),

    ("placeholder", "{messages}"),

    ("user", "{input}")
])

# ============================================================
# REPO SEARCH NODE
# ============================================================

def repo_search(state: RobinState):

    query = state.get("reasoning") or state["messages"][-1].content

    print(f"🔍 [REPO SEARCH] {query}")

    try:

        docs = repo_vault.similarity_search(query, k=4)

        context = "CODEBASE CONTEXT:\n\n" + "\n".join(

            d.page_content for d in docs

        )

    except Exception as e:

        context = f"Repo search failed: {e}"

    return {"context": context}


# ============================================================
# BOOK SEARCH NODE
# ============================================================

def book_search(state: RobinState):

    query = state["messages"][-1].content

    print("📚 [BOOK SEARCH]")

    try:

        docs = book_vault.similarity_search(query, k=6)

        context = "LITERATURE CONTEXT:\n\n" + "\n".join(

            d.page_content for d in docs

        )

    except Exception as e:

        context = f"Book search failed: {e}"

    return {"context": context}


# ============================================================
# PERSONAL SEARCH NODE
# ============================================================

def personal_search(state: RobinState):

    query = state["messages"][-1].content

    print("🧠 [MEMORY SEARCH]")

    try:

        mems = search_memory(query)

        context = "PERSONAL MEMORY:\n\n" + "\n".join(mems)

    except Exception as e:

        context = f"Memory search failed: {e}"

    return {"context": context}


# ============================================================
# SPECIALIST NODE (MCP TOOL EXECUTION)
# ============================================================

async def specialist_node(state: RobinState):

    print("🔌 [SPECIALIST → MCP QWEN]")

    query = state["messages"][-1].content

    history = state["messages"][:-1]

    response = await call_mcp_agent(query, history)

    print(f"📡 TOOL RESULT:\n{response}")

    return {
        "context": response,
        "messages": [
            AIMessage(content=response)
        ]
    }

# ============================================================
# ORACLE NODE
# ============================================================

def oracle(state: RobinState):

    global current_key_index

    context = state.get("context", "")

    messages = [

        SystemMessage(content=get_combined_prompt(context))

    ] + state["messages"]

    model_choice = state.get("model_choice", "1")

    response = None


    # LOCAL MODE
    if model_choice == "1":

        print("🧠 [ORACLE → LLAMA3 LOCAL]")

        try:

            response = local_oracle_llm.invoke(messages)

        except Exception as e:

            response = AIMessage(

                content=f"Local model error: {e}"

            )


    # GEMINI MODE
    elif model_choice == "2":

        attempts = 0

        while attempts < len(GEMINI_KEYS):

            try:

                llm = get_current_gemini()

                response = llm.invoke(messages)

                break

            except Exception:

                current_key_index += 1

                attempts += 1

        if not response:

            print("🌪️ Gemini failed → using local fallback")

            response = local_oracle_llm.invoke(messages)


    # MEMORY SAVE
    try:

        user_msg = state["messages"][-1].content

        ai_msg = response.content if hasattr(response, "content") else str(response)

        add_to_memory(user_msg, ai_msg)

        print("💾 Memory saved")

    except Exception as e:

        print(f"⚠️ Memory save skipped: {e}")


    if not response:

        response = AIMessage(

            content="Error: Oracle failed."

        )

    return {

        "messages": [

            response

        ]

    }
