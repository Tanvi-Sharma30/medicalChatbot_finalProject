# Smart Research Assistant (RAG-based Knowledge System)

A Retrieval-Augmented Generation assistant: upload documents, ask questions
in natural language, get answers grounded in your own content — with
source citations and automated quality scoring on every answer.

This started as a domain-specific Medical Chatbot and has been generalized
into the configurable research assistant described in the assignment brief,
while keeping the medical persona available as the domain-specific
extension called out in that brief.

## Features

**Core**
- Document upload (PDF/TXT/MD) and live ingestion — no restart needed
- Context-aware Q&A, grounded in retrieved chunks
- Source-backed responses: every answer shows which file/page it came from
- Multi-turn conversational memory (follow-up questions are reformulated
  against chat history before retrieval, via `create_history_aware_retriever`)

**Vector store — swappable, no code changes needed**
- `faiss` (default) — fully local, zero API keys, good for grading/demos
- `chroma` — local, persistent, process-safe
- `pinecone` — managed cloud store, for production-style deployments

Switch backends by setting `VECTOR_BACKEND` in `.env`.

**Evaluation**
- Every answer is scored for **Faithfulness**, **Answer Relevancy**, and
  **Context Precision** using [RAGAs](https://docs.ragas.io/), reusing the
  same Groq LLM and local embeddings already configured (no separate
  OpenAI key needed).
- If RAGAs or the judge call fails for any reason, scoring falls back to a
  fast local heuristic automatically — evaluation never breaks the chat.

**Two front-ends, same RAG core**
- `app.py` — Flask chat UI (original), now with an upload panel, source
  citations, and eval-score badges on each answer
- `streamlit_app.py` — Streamlit UI, satisfying the assignment's named
  tech stack, sharing the exact same retrieval/evaluation code

**Domain personas**
- `general` — the domain-agnostic "Smart Research Assistant" from the
  assignment brief
- `medical` (default) — the original Medical Assistant behavior (exercise
  tips, disease triage, YouTube suggestions, health reports)
- `legal`, `finance` — additional domain-specific extensions

Switch via `ASSISTANT_PERSONA` in `.env`.

## How to run

### 1. Set up the environment
```bash
conda create -n assistant python=3.10 -y
conda activate assistant
pip install -r requirements.txt
```

### 2. Configure
```bash
cp .env.example .env
# then edit .env — at minimum set GROQ_API_KEY
```
The default config (`VECTOR_BACKEND=faiss`) needs **no other API keys** to run.

### 3. Ingest the starter document set (optional)
Put PDFs in `data/` (a sample medical textbook is included), then:
```bash
python help.py
```
You can skip this step entirely and just upload documents from the UI instead.

### 4. Run the app

Flask UI:
```bash
python app.py
# open http://localhost:8081
```

Streamlit UI:
```bash
streamlit run streamlit_app.py
```

## Tech stack

| Layer | Tool |
|---|---|
| Orchestration | LangChain |
| Vector store | FAISS / ChromaDB / Pinecone (swappable) |
| Embeddings | HuggingFace `sentence-transformers/all-MiniLM-L6-v2` |
| LLM | Groq (`llama-3.1-8b-instant`) via `langchain-groq` |
| Evaluation | RAGAs (faithfulness, answer relevancy, context precision) |
| UI | Flask + Bootstrap, or Streamlit |

## Project structure
```
src/
  config.py        # central settings: backend, persona, chunking, paths
  helper.py         # PDF loading, chunking, embeddings
  vector_store.py    # FAISS / Chroma / Pinecone, one shared interface
  ingest.py           # shared ingestion pipeline (CLI script + live upload)
  evaluation.py        # RAGAs scoring with heuristic fallback
  prompt.py             # persona-based system prompts
  report_generator.py   # conversation -> summary report
  youtube_finder.py       # optional supporting video links (medical persona)
app.py               # Flask UI
streamlit_app.py      # Streamlit UI
help.py                # CLI: bulk-ingest data/ into the vector store
```

---

# AWS-CICD-Deployment-with-Github-Actions

## 1. Login to AWS console.

## 2. Create IAM user for deployment

	#with specific access

	1. EC2 access : It is virtual machine

	2. ECR: Elastic Container registry to save your docker image in aws


	#Description: About the deployment

	1. Build docker image of the source code

	2. Push your docker image to ECR

	3. Launch Your EC2 

	4. Pull Your image from ECR in EC2

	5. Lauch your docker image in EC2

	#Policy:

	1. AmazonEC2ContainerRegistryFullAccess

	2. AmazonEC2FullAccess

	
## 3. Create ECR repo to store/save docker image
    - Save the URI: <your-account-id>.dkr.ecr.<region>.amazonaws.com/<repo-name>

	
## 4. Create EC2 machine (Ubuntu) 

## 5. Open EC2 and Install docker in EC2 Machine:
	
	
	#optinal

	sudo apt-get update -y

	sudo apt-get upgrade
	
	#required

	curl -fsSL https://get.docker.com -o get-docker.sh

	sudo sh get-docker.sh

	sudo usermod -aG docker ubuntu

	newgrp docker
	
# 6. Configure EC2 as self-hosted runner:
    setting>actions>runner>new self hosted runner> choose os> then run command one by one


# 7. Setup github secrets:

   - AWS_ACCESS_KEY_ID
   - AWS_SECRET_ACCESS_KEY
   - AWS_DEFAULT_REGION
   - ECR_REPO
   - GROQ_API_KEY
   - PINECONE_API_KEY (only if VECTOR_BACKEND=pinecone)
# medicalChatbot_finalProject
