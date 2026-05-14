# ============================================================
# ROBIN MCP BRIDGE
# ============================================================

import asyncio
import sys
import os

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from langchain_ollama import ChatOllama

from langgraph.prebuilt import create_react_agent
from langchain_mcp_adapters.tools import load_mcp_tools

from langchain_core.messages import HumanMessage, SystemMessage


# ============================================================
# CONFIG
# ============================================================

PRIMARY_MODEL = "llama3.1:8b"
FALLBACK_MODEL = "llama3.1:8b"

BASE_DIR = os.getcwd()

SERVER_SCRIPT = os.path.join(
    BASE_DIR,
    "MCP_AGENT",
    "mcp_server.py"
)


# ============================================================
# SYSTEM CONTEXT (CRITICAL)
# ============================================================

SYSTEM_CONTEXT = """
You are Robin Specialist.

You are a TOOL EXECUTION AGENT.

CRITICAL RULES:

• If a tool can solve the task → CALL the tool
• NEVER explain tools
• NEVER output instructions
• NEVER output examples
• ONLY execute tools

Follow tool schema EXACTLY.

CORRECT:

write_file(
 path="todo/index.html",
 content="<html>Hello</html>"
)

WRONG:

write_file(exists=False)

Available tools:

- list_directory(path)
- read_file(path)
- write_file(path, content)
- web_search(query)
- get_latest_news(source)
- speak(text)

You are an executor.
"""


# ============================================================
# LOAD MODELS
# ============================================================

def load_qwen():

    print("🧠 [QWEN] Loading model...")

    return ChatOllama(
        model=PRIMARY_MODEL,
        temperature=0,
        num_predict=1024,
    )


def load_mistral():

    print("🌪️ [MISTRAL] Loading fallback model...")

    return ChatOllama(
        model=FALLBACK_MODEL,
        temperature=0,
        num_predict=1024,
    )


# ============================================================
# CLEAN RESPONSE
# ============================================================

def parse_response(result):

    try:

        msg = result["messages"][-1]

        content = msg.content

        if isinstance(content, list):

            text = ""

            for block in content:

                if isinstance(block, dict):

                    text += block.get("text", "")

                else:

                    text += str(block)

            return text.strip()

        return str(content).strip()

    except Exception as e:

        print(f"⚠️ Parse error: {e}")

        return "Parse error"


# ============================================================
# MCP AGENT EXECUTION
# ============================================================

async def call_mcp_agent(prompt, history):

    server_params = StdioServerParameters(

        command=sys.executable,

        args=[SERVER_SCRIPT],

        env=os.environ.copy()
    )

    async with stdio_client(server_params) as (read, write):

        async with ClientSession(read, write) as session:

            print("🔌 [MCP] Initializing session...")

            await session.initialize()

            print("🧰 [MCP] Loading tools...")

            tools = await load_mcp_tools(session)

            print(f"✅ Loaded tools: {[t.name for t in tools]}")


            # ====================================================
            # PRIMARY: QWEN
            # ====================================================

            try:

                llm = load_qwen()

                agent = create_react_agent(
                    llm,
                    tools,
                    prompt=SYSTEM_CONTEXT
                )

                messages = [

                    SystemMessage(content=SYSTEM_CONTEXT),

                    *history,

                    HumanMessage(content=prompt)
                ]

                print("⚡ [QWEN] Executing...")

                result = await agent.ainvoke({

                    "messages": messages
                })

                print("✅ Qwen success")

                return parse_response(result)


            except Exception as e:

                print(f"⚠️ Qwen failed: {e}")


            # ====================================================
            # FALLBACK: MISTRAL
            # ====================================================

            try:

                llm = load_mistral()

                agent = create_react_agent(
                    llm,
                    tools,
                    prompt=SYSTEM_CONTEXT
                )

                messages = [

                    SystemMessage(content=SYSTEM_CONTEXT),

                    *history,

                    HumanMessage(content=prompt)
                ]

                print("⚡ [llama3.1:8b] Executing...")

                result = await agent.ainvoke({

                    "messages": messages
                })

                print("✅ Mistral success")

                return "(Fallback mode)\n\n" + parse_response(result)


            except Exception as e:

                print("❌ CRITICAL FAILURE")

                return f"Critical failure:\n{e}"


# ============================================================
# TEST MODE
# ============================================================

if __name__ == "__main__":

    async def test():

        result = await call_mcp_agent(

            "Get latest AI news",

            []
        )

        print("\n=== RESULT ===\n")

        print(result)


    asyncio.run(test())
