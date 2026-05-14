from mem0 import Memory
from config import MEMORY_CONFIG, USER_ID, MEM_COLLECTION

print(f"🧠 Initializing Memory Engine [Collection: {MEM_COLLECTION}]...")

try:
    if "vector_store" in MEMORY_CONFIG:
        MEMORY_CONFIG["vector_store"]["config"]["collection_name"] = MEM_COLLECTION
    
    mem_client = Memory.from_config(MEMORY_CONFIG)
except Exception as e:
    print(f"❌ Mem0 Init Failed: {e}")
    mem_client = None


def search_memory(query, user_id=USER_ID):
    if not mem_client: return []
    try:
        search_results = mem_client.search(query=query, user_id=user_id)
        if isinstance(search_results, dict):
            results = search_results.get("results", [])
        else:
            results = search_results
        return [res.get('memory') for res in results if isinstance(res, dict) and 'memory' in res]
    except Exception as e:
        print(f"⚠️ Memory Search Error: {e}")
        return []



# def add_to_memory(user_input, ai_response):
#     """Hand over conversation to Mem0 to extract facts into robin_memories."""
#     if not mem_client:
#         return

#     # 1. VALIDATION: Prevent saving errors or empty turns
#     if not ai_response or any(err in str(ai_response) for err in ["429", "RESOURCE_EXHAUSTED"]):
#         return

#     try:
#         # 2. CONSTRUCT INTERACTION
#         # Mem0 uses the LLM (Llama 3) to process this string and extract facts
#         interaction = f"User: {user_input} | Assistant: {ai_response}"
        
#         # 3. USE CORRECT IDENTIFIER
#         # We use USER_ID (manoj_palla) to match your Qdrant index
#         mem_client.add(interaction, user_id=USER_ID) 
        
#         print(f"✅ Conversation fact-checked and saved to {MEM_COLLECTION}.")
#     except Exception as e:
#         # Catching 'Error: 7' or similar update errors seen in logs
#         print(f"⚠️ Mem0 Update Warning: {e}")




def add_to_memory(user_input, ai_response, user_id=USER_ID):
    if not mem_client:
        return

    try:
        mem_client.add(
            messages=[
                {"role": "user", "content": user_input},
                {"role": "assistant", "content": ai_response}
            ],
            user_id=user_id
        )
        print(f"✅ Memory saved to {MEM_COLLECTION}")

    except Exception as e:
        print(f"⚠️ Mem0 error: {e}")