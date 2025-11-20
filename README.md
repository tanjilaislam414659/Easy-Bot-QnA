# Easy-Bot-QnA: Educational PDF Q&A Chatbot

This project is a small **retrieval-augmented Q&A chatbot** for educational PDFs.
It loads a course PDF (e.g., lecture notes), splits the text into chunks, builds
embeddings, and uses an open-source LLM to answer questions based on the content.

## Features

- Works with `.pdf` or `.txt` files placed in the `data/` folder
- Automatically picks a study file from `data/`
- Extracts and cleans text from PDFs using `pdfplumber`
- Splits text into chunks and builds embeddings with `SentenceTransformers`
- Uses an open-source chat model (`TinyLlama/TinyLlama-1.1B-Chat-v1.0`)
- Answers questions based **only** on the provided material

## Project Structure

```text
Easy-Bot-QnA/
├── data/
│   └── <your_pdf_or_txt_here>
├── qa_chatbot.py
├── requirements.txt
└── README.md
