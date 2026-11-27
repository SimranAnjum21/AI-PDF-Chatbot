
from google import genai
from dotenv import load_dotenv
import os
import time

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

client = genai.Client(api_key=api_key)

for attempt in range(3):
    try:
        response = client.models.generate_content(
            model="gemini-3.1-flash-lite",
            contents="Explain AI PDF Chatbot in simple words."
        )

        print("Gemini Response:")
        print(response.text)
        break

    except Exception as e:
        print("Attempt:", attempt + 1)
        print("Error:", e)

        if attempt < 2:
            wait_time = 2 ** (attempt + 1)
            print(f"Retrying after {wait_time} seconds...")
            time.sleep(wait_time)
        else:
            print("Please try again later.")
