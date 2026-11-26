import json
import os
import sys
from pathlib import Path
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from sklearn.feature_extraction.text import HashingVectorizer

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")

if not OPENAI_API_KEY or not PINECONE_API_KEY:
    print("Error: OPENAI_API_KEY and PINECONE_API_KEY must be set in .env")
    sys.exit(1)

pc = Pinecone(api_key=PINECONE_API_KEY)
INDEX_NAME = "banoqabil-rag-index"
DIM = 768

existing = [idx["name"] for idx in pc.list_indexes()]
if INDEX_NAME in existing:
    if pc.describe_index(INDEX_NAME).dimension != DIM:
        pc.delete_index(INDEX_NAME)
        existing.remove(INDEX_NAME)

if INDEX_NAME not in existing:
    print(f"Creating Pinecone index '{INDEX_NAME}'...")
    pc.create_index(
        name=INDEX_NAME,
        dimension=DIM,
        metric="cosine",
        spec=ServerlessSpec(cloud="aws", region="us-east-1"),
    )
    print("Index created successfully!")

index = pc.Index(INDEX_NAME)
vectorizer = HashingVectorizer(n_features=DIM, alternate_sign=False, norm="l2")

def get_embedding(text: str):
    return vectorizer.transform([text]).toarray()[0].tolist()

def load_and_upsert(json_path="banoqabil_kb.json"):
    print(f"Loading knowledge base from {json_path}...")
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    stats = index.describe_index_stats()
    if stats.get("total_vector_count", 0) > 0:
        print(f"Index already has {stats['total_vector_count']} vectors. Skipping upsert.")
        return

    vectors = []
    print("Generating embeddings and upserting to Pinecone...")
    for i, item in enumerate(data):
        title = item.get("title", "")
        text = item.get("text", "")
        url = item.get("url", "https://banoqabil.pk")
        if not text.strip():
            continue
        # Split long text into chunks
        chunk_size = 1000
        for c_idx in range(0, len(text), chunk_size):
            chunk = text[c_idx:c_idx + chunk_size]
            full_text = f"{title}\n{chunk}"
            emb = get_embedding(full_text)
            if sum(x * x for x in emb) == 0:
                continue
            vectors.append({
                "id": f"bq_{i}_{c_idx}",
                "values": emb,
                "metadata": {"url": url, "title": title, "text": chunk}
            })

    batch_size = 100
    for b in range(0, len(vectors), batch_size):
        index.upsert(vectors=vectors[b:b + batch_size])
    print(f"Successfully upserted {len(vectors)} chunks to Pinecone!")

llm = ChatOpenAI(
    model="openai/gpt-oss-20b",
    api_key=OPENAI_API_KEY,
    base_url="https://api.groq.com/openai/v1",
    temperature=0.3,
)

prompt = ChatPromptTemplate.from_template(
    "You are Bano Qabil AI Assistant. Use the context below to answer the user's question.\n\n"
    "Context:\n{context}\n\n"
    "Question: {question}\n"
    "Answer:"
)
chain = prompt | llm | StrOutputParser()

def ask_assistant(question: str):
    q_emb = get_embedding(question)
    res = index.query(vector=q_emb, top_k=4, include_metadata=True)
    contexts = []
    sources = []
    for m in res.get("matches", []):
        meta = m.get("metadata", {})
        contexts.append(meta.get("text", ""))
        u = meta.get("url", "")
        if u and u not in sources:
            sources.append(u)

    context_str = "\n\n---\n\n".join(contexts)
    answer = chain.invoke({"context": context_str, "question": question})
    print("\n[Bano Qabil Assistant]:")
    print(answer)
    print("\n[Sources]:")
    for s in sources:
        print(f"- {s}")

if __name__ == "__main__":
    kb_path = sys.argv[1] if len(sys.argv) > 1 else "banoqabil_kb.json"
    load_and_upsert(kb_path)
    print("\n=== Bano Qabil RAG Assistant Ready! (type 'quit' to exit) ===")
    while True:
        try:
            q = input("\nAsk a question: ").strip()
            if q.lower() in ("quit", "exit", "q"):
                break
            if q:
                ask_assistant(q)
        except (KeyboardInterrupt, EOFError):
            break
