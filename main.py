import warnings
import asyncio  # Required for async execution
import sys
import uuid
import time
from graph import robin_app
from langchain_core.messages import AIMessageChunk

# 1. SILENCE THE WARNINGS
warnings.filterwarnings("ignore", category=DeprecationWarning)

# ASCII Colors
GREEN = "\033[92m"
CYAN = "\033[96m"
YELLOW = "\033[93m"
RED = "\033[91m"
RESET = "\033[0m"

def print_banner():
    print(f"{CYAN}=========================================={RESET}")
    print(f"{CYAN}     🚀 ROBIN 2.0 | AI ARCHAEOLOGIST        {RESET}")
    print(f"{CYAN}     System: ONLINE | Memory: CONNECTED      {RESET}")
    print(f"{CYAN}=========================================={RESET}")

def get_model_choice():
    while True:
        print(f"\n{YELLOW}Select Neural Engine:{RESET}")
        print(" [1] Llama 3 (Local - RTX 4060 Acceleration)")
        print(" [2] Gemini 2.5 (Cloud - 6-Key Rotation)")
        choice = input(f"{YELLOW}>>> Select (1/2): {RESET}").strip()
        if choice in ["1", "2"]: return choice
        print(f"{RED}❌ Invalid selection. Please type 1 or 2.{RESET}")

async def chat_loop():
    """Main asynchronous chat loop to support the Specialist Node."""
    try:
        print_banner()
        choice = get_model_choice()
        
        if choice == "1":
            print(f"\n{GREEN}🟢 System locked to LOCAL. Leveraging RTX 4060.{RESET}")
        else:
            print(f"\n{GREEN}🔵 System locked to CLOUD. Auto-Rotation active.{RESET}")

        thread_id = str(uuid.uuid4())
        config = {"configurable": {"thread_id": thread_id}}
        
        print(f"\n{CYAN}--- BEGIN TRANSMISSION (Session ID: {thread_id[:8]}) ---{RESET}")

        while True:
            try:
                # input() is blocking, but acceptable here for a CLI chat loop
                user_input = input(f"\n👤 {YELLOW}Manoj:{RESET} ").strip()
                
                if user_input.lower() in ["exit", "quit", "bye"]:
                    print(f"\n{RED}🛑 System Shutdown.{RESET}")
                    break
                if not user_input: continue

                inputs = {
                    "messages": [("user", user_input)], 
                    "model_choice": choice
                }
                
                print(f"\n🚢 {CYAN}Robin:{RESET} ", end="", flush=True)

                # --- ASYNC STREAMING LOGIC ---
                # We use 'astream' because the specialist node is async
                async for msg, metadata in robin_app.astream(
                    inputs, 
                    config=config, 
                    stream_mode="messages"
                ):
                    current_node = metadata.get("langgraph_node")
                    
                    # We only want to stream tokens from the 'oracle' node
                    if current_node == "oracle":
                        if hasattr(msg, "content"):
                            print(msg.content, end="", flush=True)
                
                print() # New line after the response is finished

            except KeyboardInterrupt:
                print(f"\n{RED}🛑 Interrupted by User.{RESET}")
                break
            except Exception as e:
                print(f"\n{RED}❌ Runtime Error: {e}{RESET}")
                print(f"{YELLOW}🔄 Attempting to recover... Try again.{RESET}")

    except Exception as e:
        print(f"{RED}❌ Critical Startup Error: {e}{RESET}")

if __name__ == "__main__":
    # Fix for Windows asyncio event loop policy
    if sys.platform.startswith("win"):
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    
    # Bootstrap the async chat session
    asyncio.run(chat_loop())