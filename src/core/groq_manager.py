import os
from groq import Groq
import dotenv

dotenv.load_dotenv()

client = Groq(api_key=os.getenv("GROQ_API_KEY"))



def groq_api(content):
    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[
            {"role": "user", "content": content}
        ]
    )
    
    return response.choices[0].message.content