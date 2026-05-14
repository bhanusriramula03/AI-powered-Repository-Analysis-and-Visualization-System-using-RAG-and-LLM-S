from openai import OpenAI
import requests

# No API key needed for local Ollama, but the library requires a string
client = OpenAI(
    base_url="http://localhost:11434/v1",
    api_key="ollama" 
)

def get_weather(city: str):
    url = f"http://wttr.in/{city.lower()}?format=%C+%t"
    try:
        response = requests.get(url)
        if response.status_code == 200:
            return f"The weather in {city} is {response.text}"
        return "Weather data unavailable."
    except Exception as e:
        return f"Error: {e}"

def main():
    user_query = input("➡️ :  ")
    
    try:
        # Changed model to the Ollama version of Qwen 2.5 7B
        response = client.chat.completions.create(
            model="llama3.1:8b",
            messages=[
                {"role": "user", "content": user_query}
            ]
        )

        print(f"🤖 : {response.choices[0].message.content}")
    except Exception as e:
        print(f"❌ Error: Make sure Ollama is running! \n{e}")

if __name__ == "__main__":
    # Test weather function
    print(get_weather("goa"))
    
    # Run the AI chat
    main()