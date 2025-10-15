from openai import OpenAI
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.neighbors import NearestNeighbors
import numpy as np

# --- Load your data ---
df = pd.read_csv("notices_text.csv")
embeddings = np.load("embeddings.npy")

# --- Load embedding model ---
model = SentenceTransformer('all-MiniLM-L6-v2')
nn = NearestNeighbors(n_neighbors=3, metric='cosine')
nn.fit(embeddings)

# --- Connect to OpenRouter ---
client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key="API KEY"
)

def ask_gpt_deepseek(question):
    q_emb = model.encode([question])
    distances, indices = nn.kneighbors(q_emb)
    context = "\n\n".join(df.loc[idx, 'Text'][:800] for idx in indices[0])

    prompt = f"""
    You are a university assistant chatbot.
    Use the following university notices to answer accurately and concisely.
    Notices:
    {context}

    Question: {question}
    """

    response = client.chat.completions.create(
        model="deepseek/deepseek-chat",  # model name for DeepSeek
        messages=[{"role": "user", "content": prompt}]
    )

    return response.choices[0].message.content
