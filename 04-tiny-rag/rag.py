# So we can calculate similarity without extra libraries.
import math

# used for clean windows and linux file paths
from pathlib import Path

# `embed` (turns texts into vectors) and `chat` (generates the final answer)
from ollama import chat, embed

# required imports for qdrant
import hashlib
import uuid
from datetime import date
from qdrant_client import QdrantClient, models

COLLECTION_NAME = "clinic_docs"

EMBED_MODEL = "nomic-embed-text:latest"
CHAT_MODEL = "llama3.2:3b"

def split_by_paragraph(text):
    raw_parts = text.split("\n\n")
    
    chunks = []
    
    for part in raw_parts:
        cleaned = part.strip()
        
        if cleaned:
            chunks.append(cleaned)
            
    return chunks

# Bigger picture: slide a 200-char window across text, repeating 40 chars each time
def split_fixed_overlap(text, chunk_size=200, overlap=40):
    # Safety check: if overlap >= chunk_size, the window gets stuck (infinite loop)
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    # Safety check: chunk size must be > 0 and overlap can't be negative
    if chunk_size <= 0 or overlap < 0:
        raise ValueError("chunk_size must be positive and overlap cannot be negative")

    # How far forward to move the window each time (200 - 40 = 160)
    step = chunk_size - overlap

    # Empty list for our finished chunks, and put our starting finger at character 0
    chunks = []
    start = 0

    # Keep repeating while our starting finger is still inside the text
    while start < len(text):
        # The right edge of the window is 200 characters past start
        end = start + chunk_size

        # Grab characters from start up to (not including) end, then trim outer spaces
        chunk = text[start:end].strip()

        # Keep the chunk only if it actually has text in it
        if chunk:
            chunks.append(chunk)

        # If this window already hit the end of the file, stop now
        # (prevents creating a tiny leftover stub of text you already grabbed)
        if end >= len(text):
            break

        # Slide the left edge forward by 160 so 40 characters overlap with the previous chunk
        start = start + step

    # Send the finished list of chunks back to Step #1
    return chunks

# --- INGESTION -#1 Load Source Files ----

# Points to the `docs/` folder right next to this script (works no matter which folder you run Python from).
docs_folder = Path(__file__).parent/"docs" 

# Finds every `.txt` file in sorted order so runs are repeatable.
# glob: Iterate over this subtree and yield all existing files (of any kind, including directories) matching the given relative pattern.
doc_paths = sorted(docs_folder.glob("*.txt"))

# Fails with an exception if there are no files under docs folder
if not doc_paths:
    raise FileNotFoundError(f"No .txt files found in {docs_folder}")

# read doc names for `citations` for LLM so our answers can tell which file the model referenced
doc_names = []
doc_texts = []

for path in doc_paths:
    text = path.read_text(encoding="utf-8").strip()
    
    if path.name == "clinic_faq.txt":
        chunks = split_by_paragraph(text=text) # option A
        # chunks = split_fixed_overlap(text=text) # option B
        
        for i, chunk in enumerate(chunks, start=1):
            doc_names.append(f"{path.name}#chunk-{i}")
            doc_texts.append(chunk)
    else:
        doc_names.append(path.name)
        doc_texts.append(text)


print(f"=== 1. LOADED {len(doc_names)} DOCUMENTS ===")
print(doc_names)

print("\n=== CHUNK PREVIEW ===")
for name, body in zip(doc_names, doc_texts):
    if name.startswith("clinic_faq.txt"):
        print(f"\n[{name}] ({len(body)} chars)")
        print(body)

# --- INGESTION - #2 EMBED DOCUMENTS (TEXT > VECTORS) ---

# the following line adds "search_document" keyword at the start of every document. This helps nomic-embed-text, the embedding model work better
doc_inputs = [f"search_document: {text}" for text in doc_texts]

# print(doc_inputs[0], doc_inputs[1])

# Send all 3 documents to `nomic-embed-text` in a single batch call.
# turns words into coordinates of `meaning`, so "renew meds" sits near "prescription refill"
# these coordinates are called "vectors"

doc_embed_response = embed(model=EMBED_MODEL, input=doc_inputs)

doc_vectors =  doc_embed_response.embeddings

# print("vectors: ", doc_vectors)

# Prints how many numbers live in one vector and peeks at the first 5
# Once embedded, every document is now just a list of decimal coordinates, that's literally all an embedding is!

print("\n === 2. EMBEDDING PREVIEW ===")
print(f"Vector dimensions: {len(doc_vectors[0])}")
print(f"First 5 numbers of {doc_names[0]}: {[round(x, 4) for x in doc_vectors[0][:5]]}")

# --- Step 3: Connect to Qdrant and Ensure collection exists ---
client = QdrantClient(url="http://localhost:6333")

if not client.collection_exists(collection_name=COLLECTION_NAME):
    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=models.VectorParams(
            size = len(doc_vectors[0]),
            
            distance = models.Distance.COSINE
        ),
    )
    

# --- Step 3.2: Upsert Chunks into Qdrant ---
points = []
for i, (name, text, doc_vec) in enumerate(zip(doc_names, doc_texts, doc_vectors)):
    points.append(
        models.PointStruct(
            id = i,
            vector = doc_vec, 
            payload={
                "source": name,
                "text": text,
            }
        )
    )

client.upsert(collection_name=COLLECTION_NAME, points=points)
print(f"Saved {len(points)} chunks in Qdrant")

# --- Step 4: QUERY - EMBED USER QUESTION ---

# this `question` variable is used later down in Step 7 when designing `system` and `user` prompts
# along with the prompt usage, this question gets fed into the embedding model -> generates vector, stored in query_vector
question = "Hi, I want to get aspirin and want to know clinic hours and the refill policy as well"

# embeds the question ^ above using the matching `search_query: ` prefix and grabs vector[0]
# when we embedded the source documents, they had `search_document` at the starting
query_embed_response = embed(model=EMBED_MODEL, input=[f"search_query:{question}"])
query_vector = query_embed_response.embeddings[0]
# print("query_vector", query_vector) 

# --- Step 5: Retrieval - Cosine Similarily in Plain Python ---
# In production, a vector database (like Qdrant, pgvector, or Azure AI Search) replaces this loop for millions of chunks.
scored_docs = []

# for name, text, doc_vec in zip(doc_names, doc_texts, doc_vectors):
#     # Next line: Multiplies matching positions and sums them (the dot product).
#     # Bigger picture: High when both vectors point strongly in the same "topic" dimensions.
#     dot_product = sum(a * b for a, b in zip(query_vector, doc_vec))

#     # Next lines: Computes each vector's length (magnitude) so long docs don't unfairly beat short ones.
#     # Bigger picture: Dividing by lengths turns raw overlap into true angle similarity (Cosine Similarity).
#     query_length = math.sqrt(sum(a * a for a in query_vector))
#     doc_length = math.sqrt(sum(b * b for b in doc_vec))

#     # Try this first: Calculate `dot_product / (query_length * doc_length)` (guarding against zero length).
#     score = dot_product / (query_length * doc_length) if query_length and doc_length else 0.0

#     scored_docs.append((score, name, text))
    
# print(scored_docs)

# re-rank/sort highest similarity score to the top
# re-ranking the candidates, so LLM reads the best evidence.
# set reverse = False/True to sort them in ascending/descending order
# scored_docs.sort(key=lambda item: item[0], reverse=True)

# print("\n=== 3. RETRIEVAL SCORES (HIGHEST WINS) ===")
# for score, name, _text in scored_docs:
#     print(f"  {score:.4f} -> {name}")

# --- Step 6: Select top-k context ---
# sending only relevant chunks to LLM saves tokens, speeds up latency, and reduces distracting noise
# selects the single highest-scoring document from a sorted list of search results
# top_k = 2
# scored_docs[:top_k]: Uses Python list slicing to grab everything from the start of the scored_docs 
# list up to index 1 , because top_k=1 (meaning just the very first item, at index 0). 
# This assumes scored_docs is already sorted from highest score to lowest score, as we did above. 
# top_hits = scored_docs[:top_k]

top_k = 2
# --- Step 5 and Retrieval from Qdrant ---
search_result = client.query_points(
    collection_name=COLLECTION_NAME,
    query = query_vector,
    limit = top_k,
    with_payload=True,
)

top_hits = search_result.points

print("\n=== 3. RETRIEVAL SCORES (QDRANT COSINE, HIGHEST WINS) ===")
for hit in top_hits:
    print(f"  {hit.score:.4f} -> {hit.payload['source']}")


high = 0.8226
low = 0.4865
MIN_SCORE = (low + high)/2
if not top_hits or top_hits[0].score < MIN_SCORE:
    print("Safe exit: I do not have that information in the clinic documents. Please call clinic staff.")
    raise SystemExit(0)

# print("top_hits:", top_hits)

# Format the winning chunk with an explicit `` header
# Labeling sources inside the prompt lets the LLM tell us where every fact came from 
# the below code is when we are not using Qdrant
# context_block = "\n\n".join(
#     f"\n{text}" for _, _, text in top_hits
# )

# when using Qdrant
context_block = "\n\n".join(
    f"[{hit.payload['source']}]\n{hit.payload['text']}" for hit in top_hits
)

# print("context_block:", context_block)

# --- Step 7: Generation - Answer strictly from retrieved context ---
# builds system + user messages isolating trusted clinic facts inside <context> tags
messages = [
    {
        "role": "system",
        "content": (
            "You are a clinic front-desk assistant. "
            "Answer the visitor's question using only the facts inside <context>. "
            "Cite the source filename in square brackets, like [refills.txt]. "
            "If the answer is not inside <context>, reply exactly: "
            "I do not have that information in the clinic documents. Please call clinic staff."
        ),
    },
    {
        "role": "user",
        "content": f"<context>\n{context_block}\n</context>\n\nQuestion: {question}"
    },
]

from pydantic import BaseModel, Field, ValidationError

class CitedSources(BaseModel):
    answer : str = Field(description="Answer grounded only in the provided context.")
    cited_sources: list[str] = Field(
        description="Exact bracketed source labels copied from the context. Ex: refills.txt"
    ) 

# calls LLM model
response = chat(
    model=CHAT_MODEL,
    messages=messages,
    options={"temperature": 0, "num_predict": 300},
    format=CitedSources.model_json_schema()
)

try:
    result = CitedSources.model_validate_json(response.message.content)
except ValidationError as err:
    print("Model returnd invalid or truncated JSON: ", err)
    raise SystemExit(1)

allowed_sources = {hit.payload["source"] for hit in top_hits}
cited = set(result.cited_sources)
fake_sources = cited - allowed_sources

print("\n=== 4. GROUNDED ANSWER ===")
print(result.answer)
print(f"Cited sources: {result.cited_sources}")
print(f"Allowed sources: {sorted(allowed_sources)}")

if fake_sources:
    print(f"BLOCKED — hallucinated/unauthorized citations: {sorted(fake_sources)}")
elif not cited:
    print("WARNING — LLM answered without citing any source.")
else:
    print("VERIFIED — every citation matches a retrieved chunk.")