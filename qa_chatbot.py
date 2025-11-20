import os
import re
import glob
import numpy as np
import pdfplumber

from sentence_transformers import SentenceTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline


# ======================================================
# CONFIGURATION
# ======================================================

def find_study_file() -> str:
    """
    Look for the first .pdf or .txt file inside the data/ folder.
    Priority: PDF files first, then TXT.
    """
    pdf_files = sorted(glob.glob("data/*.pdf"))
    txt_files = sorted(glob.glob("data/*.txt"))

    if pdf_files:
        chosen = pdf_files[0]
        print(f"Using PDF file: {chosen}")
        return chosen
    elif txt_files:
        chosen = txt_files[0]
        print(f"Using TXT file: {chosen}")
        return chosen
    else:
        raise FileNotFoundError(
            "No study material found in 'data/' folder. "
            "Please place a .pdf or .txt file there."
        )


DATA_PATH = find_study_file()

LLM_MODEL_NAME = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
TOP_K_CHUNKS = 5
MAX_NEW_TOKENS = 200

# NEW SAFETY LIMITS
MAX_PAGES = 20         # only read first 20 pages from PDF
MAX_CHARS = 50_000     # keep at most 50k characters of text
MAX_CHUNKS = 300       # at most 300 chunks (hard cap)


# ======================================================
# LOAD + CLEAN TEXT
# ======================================================
def clean_text(text: str) -> str:
    """Clean extracted text: remove multiple spaces, fix hyphens, etc."""
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"-\s+", "", text)
    return text.strip()


def load_study_material(path: str) -> str:
    """Load either PDF or TXT file, with safety limits for size."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Study material not found: {path}")

    print(f"[DEBUG] Loading file: {path}")

    # TXT file
    if path.lower().endswith(".txt"):
        with open(path, "r", encoding="utf-8") as f:
            text = f.read()
        text = clean_text(text)

    # PDF file
    elif path.lower().endswith(".pdf"):
        text = ""
        with pdfplumber.open(path) as pdf:
            num_pages = len(pdf.pages)
            print(f"[DEBUG] PDF has {num_pages} pages.")
            for i, page in enumerate(pdf.pages):
                if i >= MAX_PAGES:
                    print(f"[DEBUG] Reached MAX_PAGES={MAX_PAGES}, stopping PDF read.")
                    break
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
        text = clean_text(text)

    else:
        raise ValueError("Unsupported file format. Use .txt or .pdf.")

    # Limit total characters
    print(f"[DEBUG] Raw text length before truncation: {len(text)}")
    if len(text) > MAX_CHARS:
        print(f"[DEBUG] Text longer than MAX_CHARS={MAX_CHARS}, truncating.")
        text = text[:MAX_CHARS]

    print(f"[DEBUG] Final text length: {len(text)} characters.")
    return text


# ======================================================
# CHUNKING
# ======================================================
def chunk_text(text: str) -> list:
    chunks = []
    length = len(text)

    print(f"[DEBUG] Starting chunking. Text length = {length}")

    for start in range(0, length, CHUNK_SIZE):
        end = min(start + CHUNK_SIZE, length)
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if len(chunks) >= MAX_CHUNKS:
            print(f"[DEBUG] Reached MAX_CHUNKS={MAX_CHUNKS}, stopping chunking.")
            break

    print(f"[DEBUG] Created {len(chunks)} chunks.")
    return chunks


# ======================================================
# EMBEDDINGS
# ======================================================
def build_embeddings(chunks: list):
    print(f"[DEBUG] Building embeddings for {len(chunks)} chunks...")
    embedder = SentenceTransformer(EMBEDDING_MODEL_NAME)
    embeddings = embedder.encode(chunks, normalize_embeddings=True)
    print("[DEBUG] Embeddings built.")
    return embedder, np.array(embeddings)


def retrieve_relevant_chunks(question: str, chunks, embedder, embeddings):
    q_embed = embedder.encode([question], normalize_embeddings=True)[0]
    scores = np.dot(embeddings, q_embed)
    top_idx = np.argsort(scores)[-TOP_K_CHUNKS:][::-1]
    return [chunks[i] for i in top_idx]


# ======================================================
# LLM LOADER
# ======================================================
def load_llm():
    print("[DEBUG] Loading LLM...")
    tokenizer = AutoTokenizer.from_pretrained(LLM_MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(LLM_MODEL_NAME)

    generator = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=MAX_NEW_TOKENS,
        do_sample=True,
        temperature=0.2,
        top_p=0.9,
    )
    print("[DEBUG] LLM loaded.")
    return generator


# ======================================================
# PROMPT BUILDER
# ======================================================
def build_prompt(chunks, question):
    context = "\n\n---\n\n".join(chunks)

    prompt = f"""
You are a helpful teaching assistant.
Use ONLY the following course material to answer the question:

COURSE MATERIAL:
{context}

QUESTION: {question}

If the answer is not in the material, say "I am not sure from the provided material."
"""
    return prompt.strip()


# ======================================================
# MAIN CHAT LOOP
# ======================================================
def main():
    print("Loading study material...")
    text = load_study_material(DATA_PATH)

    print("Chunking study material...")
    chunks = chunk_text(text)
    if not chunks:
        print("No chunks created. Check if the PDF has readable text.")
        return
    print(f"Loaded {len(chunks)} text chunks from {DATA_PATH}.")

    print("Building embeddings...")
    embedder, embeddings = build_embeddings(chunks)

    print("Loading LLM...")
    llm = load_llm()

    print("\n=========================================")
    print("     Educational Q&A Chatbot")
    print(" Ask a question or type 'exit' to quit.")
    print("=========================================\n")

    while True:
        q = input("You: ").strip()
        if q.lower() in ("exit", "quit"):
            print("Bot: Goodbye!")
            break

        if not q:
            continue

        relevant = retrieve_relevant_chunks(q, chunks, embedder, embeddings)
        prompt = build_prompt(relevant, q)

        result = llm(prompt)[0]["generated_text"]

        if result.startswith(prompt):
            answer = result[len(prompt):].strip()
        else:
            answer = result.strip()

        print("\nBot:", answer, "\n")


if __name__ == "__main__":
    main()