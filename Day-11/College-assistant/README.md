<div align="center">

# 🎓 SVEC College Assistant

**An Interactive 3D Light/Dark-Mode AI Knowledge Portal & Adaptive RAG System for Sri Vasavi Engineering College (SVEC)**

[![Live Demo](https://img.shields.io/badge/🚀_Live_Demo-Open_SVEC_Assistant-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://gen-ai-testing-training-2026-2027-eenilqew4xmjinfmxzevb6.streamlit.app/)

![Python](https://img.shields.io/badge/Python-3.13%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.69%2B-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![SQLite](https://img.shields.io/badge/Vector_Store-SQLite_TF--IDF-003B57?style=for-the-badge&logo=sqlite&logoColor=white)
![LLM](https://img.shields.io/badge/LLM-Groq_%7C_xAI_Grok-2563EB?style=for-the-badge)
![Tests](https://img.shields.io/badge/Unit_Tests-30%2F30_Passing-10B981?style=for-the-badge)
![Languages](https://img.shields.io/badge/Languages-English_%7C_Telugu-0EA5E9?style=for-the-badge)
![Live_Web](https://img.shields.io/badge/Live_Web-srivasaviengg.ac.in-8B5CF6?style=for-the-badge)
![Docker](https://img.shields.io/badge/Deploy-Streamlit_Community_Cloud-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![SVEC](https://img.shields.io/badge/SVEC-Silver_Jubilee_2001--2026-D97706?style=for-the-badge)

*Built for **Sri Vasavi Engineering College**, Pedatadepalli, Tadepalligudem – 534101, Andhra Pradesh (NAAC 'A' Grade · UGC Autonomous · AICTE Approved · JNTU Kakinada).*

**🌐 Live App:** <https://gen-ai-testing-training-2026-2027-eenilqew4xmjinfmxzevb6.streamlit.app/>

</div>

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Key Features](#2-key-features)
3. [System Architecture Diagrams](#3-system-architecture-diagrams)
4. [Complete File-by-File Guide](#4-complete-file-by-file-guide)
5. [Mathematical Formulations & Algorithms](#5-mathematical-formulations--algorithms)
6. [Technology Stack & Dependencies](#6-technology-stack--dependencies)
7. [Configuration & Provider Auto-Detection](#7-configuration--provider-auto-detection)
8. [Hyperparameters & Retrieval Modes](#8-hyperparameters--retrieval-modes)
9. [Knowledge Base Summary (Tables)](#9-knowledge-base-summary-tables)
10. [Installation, Usage & CLI Reference](#10-installation-usage--cli-reference)
11. [Testing & Quality Assurance](#11-testing--quality-assurance)
12. [Troubleshooting & Root-Cause Log](#12-troubleshooting--root-cause-log)
13. [Security & Data Privacy](#13-security--data-privacy)
14. [Future Enhancements](#14-future-enhancements)

---

## 1. Project Overview

**SVEC College Assistant** is a locally runnable, strictly grounded Retrieval-Augmented Generation (**RAG**) application that answers questions about **Sri Vasavi Engineering College (SVEC)** using `data/college_details.txt` (and any additional `.txt` files uploaded via the web UI or placed in `data/`).

Unlike naive RAG demos that slice tables mid-row and miss multi-section answers, this project combines:

- **Section-aware, deduplicated chunking** backed by a persistent **SQLite TF-IDF vector index** (`vectorstore/college_details.sqlite3`).
- **Weighted domain synonym expansion** and **section-title relevance boosting** so natural phrasing (`tuition`, `courses`, `head`, `seats`, `location`) retrieves accurately.
- **Adaptive Full-KB + RAG context routing**, which passes the complete deduplicated knowledge base (~14,392 characters) for broad, listing, comparison, or arithmetic questions (e.g., total B.Tech seat intake across 10 branches) while using focused Top-K retrieval for targeted lookups.
- **Zero-dependency external vector database** — runs completely locally with Python standard library `sqlite3` + `math` + `json`.
- **Premium 3D Spatial UI** built on Streamlit with one-click **🌙 Obsidian 3D Dark** and **☀️ Pearl 3D Light** modes, live token streaming, an interactive Knowledge Explorer, a Tuition Fee Estimator, and a live RAG Inspector.

---

## 2. Key Features

| Category | Capability | Details |
| :--- | :--- | :--- |
| **3D Visual UI** | Dual Light / Dark Mode | One-click toggle between **Obsidian 3D Dark** and **Pearl 3D Light** with frosted glassmorphism, bevelled 3D KPI cubes, rotating CSS 3D orbital SVEC crest, and tactile hover physics. |
| **Grounded AI Chat** | Live Streaming & Citations | Streams answers token-by-token, displays mode pills (`Full Knowledge Base` vs `Semantic RAG`), response latency, active model, source files, and expandable retrieved-evidence bars. |
| **Anti-Hallucination** | Strict Grounding Rules | Explicitly states when requested details (e.g., hostel mess menu, bus routes) are absent from the knowledge base instead of guessing; runs at `temperature = 0.0` for exact factual extraction. |
| **Provider Resilience** | Auto-Detection | Detects **Groq** (`gsk_...` keys), **xAI Grok** (`xai-...` keys), or any custom OpenAI-compatible API automatically — even if a Groq key is stored inside `XAI_API_KEY`. |
| **Knowledge Explorer** | Interactive Data Browser | Filterable Programs & Fees table, **Tuition Fee Estimator**, searchable **Leadership & HOD 3D Directory** with monogram avatars, 16-member Society table, and live `.txt` file upload + re-indexing. |
| **RAG Inspector** | No-LLM Retrieval Lab | Test any query and Top-K value against the local vector store to inspect exact cosine-similarity scores and matched section previews without spending API tokens. |
| **Productivity** | Follow-Ups & Exports | Dynamic non-repeating follow-up question suggestions, 👍/👎 feedback buttons, multi-turn conversation memory, and one-click **Markdown** / **JSON** transcript exports. |
| **CLI Support** | Terminal Interface | Full single-question (`-q`) and interactive multi-turn CLI via `main.py` with `--mode`, `--style`, `--k`, and `--rebuild` flags. |

---

## 3. System Architecture Diagrams

### 3.1 High-Level System Architecture

```mermaid
flowchart TD
    User["User (Web Browser or CLI)"] --> UI["Streamlit 3D UI (app/streamlit_app.py)"]
    User --> CLI["CLI Entrypoint (main.py)"]

    UI --> Ingestion["Ingestion & Parser (app/ingestion.py)"]
    UI --> RAG["RAG Engine & Provider Router (app/rag.py)"]
    CLI --> RAG

    DataDir["Knowledge Base Files (data/*.txt)"] --> Ingestion
    Ingestion --> RawDocs["LangChain Document Objects"]
    Ingestion --> Overview["Structured Overview (Programs, HODs, Society)"]
    Overview --> UI

    RawDocs --> Chunker["Section-Aware Chunker & Deduplicator"]
    Chunker --> VectorStore["SQLite Vector Store (vectorstore/college_details.sqlite3)"]
    VectorStore --> Retrieval["Weighted TF-IDF + Cosine Retrieval"]

    Retrieval --> Adapter["Adaptive Context Router (Auto / Full-KB / RAG)"]
    Adapter --> Provider{"Provider Auto-Detector"}
    Provider -->|"gsk_ key"| Groq["Groq API (openai/gpt-oss-120b)"]
    Provider -->|"xai- key"| XAI["xAI Grok API (grok-4.7)"]
    Provider -->|"LLM_BASE_URL"| Custom["Custom OpenAI-Compatible API"]

    Groq --> Response["Grounded Answer + Evidence + Follow-ups"]
    XAI --> Response
    Custom --> Response
    Response --> UI
    Response --> CLI
```

### 3.2 End-to-End Query Sequence Diagram

```mermaid
sequenceDiagram
    autonumber
    actor U as User
    participant S as Streamlit UI
    participant R as app/rag.py
    participant DB as SQLiteVectorStore
    participant LLM as Groq / xAI API

    U->>S: Submits question (typed or quick card)
    S->>R: prepare_answer_stream(question, history, mode, style, k)
    R->>R: Check _is_follow_up(question)
    alt Question is a follow-up
        R->>R: Prepend last 2 user questions to retrieval query
    else Standalone question
        R->>R: Use current question only (avoid history pollution)
    end
    R->>DB: similarity_search_with_scores(query, k)
    DB->>DB: Tokenize, apply 0.35x synonym weight, compute cosine + 0.08 boost
    DB-->>R: Top-K (Document, score) evidence pairs

    R->>R: Adaptive check (_needs_full_context OR low score OR few hits)
    alt mode == full_kb (KB <= 28,000 chars)
        R->>DB: get_all_documents() (25 unique chunks)
        DB-->>R: Full deduplicated knowledge base
    else mode == rag
        R->>R: Use Top-K retrieved chunks
    end

    R->>LLM: Stream messages (System rules + Style + History + Context + Question)
    LLM-->>S: Token stream chunks
    S-->>U: Live rendered Markdown + Mode pill + Latency
    S-->>U: Expandable Evidence bars + Fresh Follow-ups
```

### 3.3 Ingestion, Section-Aware Chunking & Deduplication Pipeline

```mermaid
flowchart LR
    Files["data/*.txt"] --> Load["load_documents()"]
    Load --> SplitMajor["Split on '====' Major Dividers"]
    SplitMajor --> SplitSub["Split on Section Headings"]
    SplitSub --> Clean["Strip Decorative '---', 'B/M/D' Markers"]
    Clean --> Infer["Infer Section Title (_infer_section_title)"]
    Infer --> Dedup{"Normalized SHA/Text Already Seen?"}
    Dedup -->|"Yes (e.g., duplicate Programs table)"| Drop["Discard Duplicate"]
    Dedup -->|"No"| SizeCheck{"Length <= 1,400 chars?"}
    SizeCheck -->|"Yes"| Keep["Keep Section Intact"]
    SizeCheck -->|"No"| SubSplit["RecursiveCharacterTextSplitter (1400 / 150)"]
    Keep --> Hash["Compute SHA-256 Index Fingerprint"]
    SubSplit --> Hash
    Hash --> Store["Persist Vectors & IDF in SQLite"]
```

### 3.4 SQLite Vector Store Entity-Relationship Schema

```mermaid
erDiagram
    CHUNKS {
        TEXT id PK "SHA-256 of source + section + order + content"
        TEXT content "Cleaned chunk text"
        TEXT source "Origin filename (e.g., college_details.txt)"
        TEXT section "Semantic heading (e.g., B.Tech Programs & Fees)"
        INTEGER order_index "Reading order index (0..N-1)"
        TEXT vector "JSON map of token -> TF-IDF weight"
    }

    INDEX_METADATA {
        TEXT key PK "'fingerprint' or 'idf'"
        TEXT value "SHA-256 corpus hash or JSON token->IDF dictionary"
    }
```

### 3.5 Provider Auto-Detection Decision Flow

```mermaid
flowchart TD
    Start["Load .env via python-dotenv"] --> ReadKey["Read LLM_API_KEY > GROQ_API_KEY > XAI_API_KEY"]
    ReadKey --> HasKey{"API Key Present?"}
    HasKey -->|"No"| Err["Raise RuntimeError with setup instructions"]
    HasKey -->|"Yes"| CheckGroq{"Starts with 'gsk_' OR GROQ_API_KEY OR groq.com URL?"}
    CheckGroq -->|"Yes"| GroqCfg["Groq: https://api.groq.com/openai/v1 | chat_completions | default openai/gpt-oss-120b"]
    CheckGroq -->|"No"| CheckCustom{"LLM_BASE_URL Set?"}
    CheckCustom -->|"Yes"| CustomCfg["Custom: LLM_BASE_URL | chat_completions | LLM_MODEL"]
    CheckCustom -->|"No"| XAICfg["xAI Grok: https://api.x.ai/v1 | responses | GROK_MODEL (grok-4.7)"]
```

### 3.6 Core Module & Class Diagram

```mermaid
classDiagram
    class Document {
        +str page_content
        +dict metadata
    }
    class EvidenceChunk {
        +str section
        +str source
        +str content
        +float score
    }
    class RAGAnswer {
        +str answer
        +list~str~ sources
        +list~EvidenceChunk~ evidence
        +str mode_used
        +list~str~ follow_ups
    }
    class ProviderConfig {
        +str provider
        +str api_key
        +str base_url
        +str model
        +str api_style
    }
    class SQLiteVectorStore {
        +Path database_path
        +index(documents, fingerprint, force_rebuild)
        +count() int
        +list_sources() list~str~
        +list_sections() list~str~
        +get_all_documents() list~Document~
        +similarity_search_with_scores(query, k) list
        +similarity_search(query, k) list~Document~
    }
    class OpenAICompatibleChatModel {
        +OpenAI client
        +str model
        +float temperature
        +invoke(messages) str
        +stream(messages) Iterator~str~
    }
    class GrokChatModel {
        +OpenAI client
        +str model
        +invoke(messages) str
        +stream(messages) Iterator~str~
    }

    RAGAnswer *-- EvidenceChunk
    SQLiteVectorStore ..> Document : stores & returns
    OpenAICompatibleChatModel ..> ProviderConfig : configured by
    GrokChatModel ..> ProviderConfig : configured by
```

### 3.7 Hybrid RRF, Multilingual Voice & Live Website Pipeline

```mermaid
flowchart LR
    Input["User Input (Text / Telugu / Mic / PDF / DOCX / XLSX / Audio / Video)"] --> Detect["Language & Media Router"]
    Detect -->|"Audio / Video"| Whisper["Groq Whisper (whisper-large-v3-turbo)"]
    Detect -->|"PDF / DOCX / XLSX / PPTX / CSV"| Parser["app/multimodal.py + app/ingestion.py"]
    Detect -->|"Telugu Query"| Hints["Telugu -> English Query Hints (app/voice.py)"]

    Whisper --> Query["Unified Query"]
    Parser --> KB["SQLite Vector Store (chunks + dense_vectors)"]
    Hints --> Query

    Query --> WordRank["Word TF-IDF Rank List"]
    Query --> CharRank["Char N-Gram Rank List"]
    Query --> DenseRank["Optional Dense Embedding Rank List (API / Sentence-Transformers)"]
    WordRank --> RRF["Reciprocal Rank Fusion (k0 = 60)"]
    CharRank --> RRF
    DenseRank --> RRF

    Query --> LiveWeb["Live Website Fetcher (https://srivasaviengg.ac.in, 30m TTL cache)"]
    RRF --> LLM["Groq / xAI LLM (EN / తెలుగు / Bilingual)"]
    LiveWeb --> LLM
    LLM --> Answer["Grounded Markdown Answer + Clickable URLs"]
    Answer --> TTS["Neural TTS (en-IN-NeerjaNeural / te-IN-ShrutiNeural)"]
```

---

## 4. Complete File-by-File Guide

```text
College-assistant/
├── .streamlit/
│   ├── config.toml                # Royal blue accent & headless server config
│   └── secrets.toml.example       # Safe template for Streamlit Community Cloud secrets
├── app/
│   ├── __init__.py                # Application package marker
│   ├── ingestion.py               # Multi-format loader & dynamic college overview parser
│   ├── multimodal.py              # PDF/DOCX/XLSX/PPTX/CSV/JSON/Audio/Video + OCR engine
│   ├── rag.py                     # Section chunker, SQLite TF-IDF + Hybrid RRF, LLM router
│   ├── scheduler.py               # Periodic live website sync daemon & CLI
│   ├── streamlit_app.py           # Responsive 3D Light/Dark Streamlit web application
│   ├── voice.py                   # English/Telugu detection, hints & Edge neural TTS
│   └── web_search.py              # Safe live fetcher for https://srivasaviengg.ac.in/
├── data/
│   ├── college_details.txt        # Primary curated SVEC knowledge base
│   └── svec_website_live.txt      # Synced live snapshot of 8 official SVEC web pages
├── evals/
│   ├── __init__.py                # Benchmark package marker
│   ├── questions.json             # 21 ground-truth test cases (15 English + 6 Telugu)
│   ├── run_eval.py                # Automated Groq model accuracy & latency runner
│   ├── results.json               # Machine-readable benchmark output (powers UI charts)
│   └── EVAL_REPORT.md             # Auto-generated Markdown evaluation summary
├── tests/
│   ├── __init__.py                # Test package marker
│   ├── test_ingestion.py          # Document loading & overview parser unit tests
│   ├── test_multimodal.py         # PDF/Word/Excel/PPTX/CSV/JSON/Audio tests
│   ├── test_rag.py                # Vector store, RRF, dedup, history & provider tests
│   └── test_advanced_features.py  # OCR, scheduler, Telugu, website & eval tests
├── vectorstore/
│   └── .gitkeep                   # Keeps directory in Git (SQLite index gitignored)
├── .env.example                   # Local environment configuration template
├── .gitignore                     # Keeps secrets, .venv & temp indexes out of Git
├── .python-version                # Pins Python 3.13
├── main.py                        # Command-line interface (single & interactive chat)
├── packages.txt                   # System apt packages for Streamlit Cloud (ffmpeg, tesseract)
├── pyproject.toml                 # Project metadata & uv dependencies (+ optional embeddings)
├── requirements.txt               # Exported dependencies for Streamlit Community Cloud
├── uv.lock                        # Deterministic lockfile for local uv installs
└── README.md                      # Complete engineering documentation
```

Every file in the repository is listed below along with its exact size, role, key contents, and **why** we used it.

### 4.1 Master File Inventory Table

| File Path | Category | Size (approx.) | Why We Used It |
| :--- | :--- | ---: | :--- |
| `main.py` | Entrypoint (CLI) | 2.8 KB | Terminal interface supporting single-shot queries, multi-turn interactive chat, index rebuilding, and RAG tuning flags. |
| `pyproject.toml` | Project Metadata | 306 B | Declares Python version (`>=3.13`) and all direct runtime dependencies managed cleanly by `uv`. |
| `uv.lock` | Lockfile | 384 KB | Pins exact transitive dependency versions and hashes for deterministic, reproducible installs across machines. |
| `.python-version` | Runtime Pin | 5 B | Instructs `uv` and Python version managers to use Python 3.13 consistently. |
| `.env` | Local Secrets | 91 B | Stores private API credentials (`XAI_API_KEY` / `GROQ_API_KEY` / model preference). Excluded from Git via `.gitignore`. |
| `.env.example` | Config Template | 379 B | Safe, committed template documenting all 3 supported provider setups (Groq, xAI Grok, Custom OpenAI-compatible). |
| `.gitignore` | VCS Rules | 109 B | Prevents secrets (`.env`, `secrets.toml`), virtualenvs (`.venv/`, `venv/`), bytecode caches, and local SQLite DB from being committed. |
| `.streamlit/config.toml` | UI Config | 59 B | Sets Streamlit's global accent (`#2563EB` royal SVEC blue) and headless server mode. |
| `app/ingestion.py` | Data Layer | 11.0 KB | Loads `.txt` knowledge base files and dynamically parses structured programs, leadership/HOD profiles, society members, and KPI stats for the UI. |
| `app/rag.py` | Core AI / RAG | 41.5 KB | Implements section-aware deduplicated chunking, persistent SQLite TF-IDF vector indexing, synonym-weighted cosine search, adaptive Full-KB routing, provider auto-detection, streaming, inline attachment context, and follow-up generation. |
| `app/multimodal.py` | Multi-Modal Ingestion | 9.5 KB | Extracts text/tables/transcripts from **PDF**, **Word (`.docx`)**, **Excel (`.xlsx`/`.xlsm`)**, **PowerPoint (`.pptx`)**, **CSV/TSV/JSON/MD/TXT**, **Audio** (`.mp3`, `.wav`, `.m4a`, `.ogg`, `.flac`), and **Video** (`.mp4`, `.mov`, `.mkv`, `.avi`, `.webm`) using `pypdf`, `python-docx`, `openpyxl`, `python-pptx`, bundled `imageio-ffmpeg`, and Groq Whisper (`whisper-large-v3-turbo`). |
| `app/streamlit_app.py` | Presentation / UI | 38 KB | High-contrast 3D Light/Dark-mode Streamlit portal with clean globe-free Hero banner, KPI cubes, Chat Assistant (text + live mic + multi-file upload), Knowledge Explorer, Fee Calculator, Upload Manager, and RAG Inspector. |
| `app/voice.py` | Voice & Telugu i18n | 5.2 KB | Detects Telugu vs English script, maps Telugu college terms to English retrieval keywords, cleans Markdown for speech, and synthesizes neural MP3 audio via `edge-tts` (`en-IN-NeerjaNeural` / `te-IN-ShrutiNeural`). |
| `app/web_search.py` | Live Website Grounding | 8.8 KB | Safely fetches `https://srivasaviengg.ac.in` and query-matched subpages (strict domain allow-list, 30-min cache, TLS chain fallback) and snapshots live pages into `data/svec_website_live.txt`. |
| `evals/__init__.py` | Benchmark Package | 70 B | Marks `evals/` as a runnable Python module (`python -m evals.run_eval`). |
| `evals/questions.json` | Eval Ground Truth | 3.6 KB | 15 curated SVEC benchmark questions covering overview, accreditation, fees, exact intake arithmetic, Principal/Director/HOD contacts, society, research, and an out-of-KB refusal control. |
| `evals/run_eval.py` | Eval Runner | 7.1 KB | Benchmarks Groq models on exact-match accuracy, fact recall, mean latency, and P95 latency; saves `evals/results.json` and `evals/EVAL_REPORT.md`. |
| `evals/results.json` | Benchmark Output | Auto-gen | Machine-readable latest evaluation results powering the Streamlit **📊 Benchmarks** tab. |
| `evals/EVAL_REPORT.md` | Benchmark Report | Auto-gen | Auto-generated Markdown leaderboard report from the latest benchmark run. |
| `app/__init__.py` | Package Marker | 48 B | Marks `app/` as a clean Python package for imports from `main.py`, `tests/`, `evals/`, and Streamlit Cloud. |
| `app/scheduler.py` | Background Sync | 5.2 KB | Periodic daemon scheduler (`threading.Event`) and standalone CLI (`--once` / `--interval-hours`) syncing `https://srivasaviengg.ac.in/` into `data/svec_website_live.txt` and persisting status in `vectorstore/sync_status.json`. |
| `data/svec_website_live.txt` | Live Website Snapshot | Auto-gen | Synced snapshot of 8 live SVEC website pages (`srivasaviengg.ac.in`, admissions, contact, NBA, NIRF, UGC disclosures, departments) bringing the index to **55 chunks**. |
| `.streamlit/secrets.toml.example` | Cloud Secrets Template | 390 B | Safe example template showing the exact keys to paste into Streamlit Community Cloud → Settings → Secrets. |
| `vectorstore/.gitkeep` | Dir Placeholder | 0 B | Preserves the `vectorstore/` folder in Git while ignoring generated `.sqlite3` and `sync_status.json` files. |
| `tests/__init__.py` | Package Marker | 46 B | Marks `tests/` as a clean Python package for `unittest discover`. |
| `requirements.txt` | Cloud Deploy Deps | Exported | Frozen `uv export --no-hashes --no-dev` dependency list for one-click Streamlit Community Cloud deployment. |
| `packages.txt` | Cloud System Deps | 57 B | System apt packages (`ffmpeg`, `tesseract-ocr`, `tesseract-ocr-eng`, `tesseract-ocr-tel`) installed automatically by Streamlit Community Cloud. |
| `tests/test_advanced_features.py` | Unit Tests | 5.3 KB | Tests multi-format `load_documents()` (PDF/DOCX/CSV/TXT), RRF fusion consensus, Telugu detection/hints/TTS cleaning, website SSRF allow-list, OCR status, scheduler lifecycle, Telugu eval cases, and eval scorer. |
| `tests/test_multimodal.py` | Unit Tests | 4.2 KB | Tests filename sanitization, PDF, DOCX, XLSX, PPTX, CSV, JSON extraction, Whisper audio hook, unsupported types, and KB saving. |
| `data/college_details.txt` | Knowledge Base | 17.2 KB | Primary factual corpus containing SVEC overview, Silver Jubilee stats, society members, contact info, leadership/HOD bios, program tables, intake, and fees. |
| `vectorstore/college_details.sqlite3` | Persisted Index | 844 KB | Auto-generated SQLite database holding 25 unique chunks, TF-IDF vectors, IDF dictionary, and corpus SHA-256 fingerprint for instant startup reuse. |
| `tests/test_ingestion.py` | Unit Tests | 2.0 KB | Verifies document loading order, empty-file error handling, program deduplication, intake math, HOD count, and society parsing. |
| `tests/test_rag.py` | Unit Tests | 9.7 KB | Verifies retrieval ranking, synonym expansion, history isolation, follow-up propagation, table deduplication, SQLite persistence, Groq auto-routing, xAI endpoint, and streaming. |
| `README.md` | Documentation | This file | Complete engineering reference covering architecture, every file, diagrams, formulas, tables, CLI, tests, and troubleshooting. |

### 4.2 Detailed Breakdown of Core Source Files

#### `main.py` — Command-Line Interface
- Parses CLI flags (`--question/-q`, `--rebuild`, `--mode`, `--style`, `--k`).
- Calls `describe_active_provider()`, `build_vector_store()`, and `create_chat_model()`.
- Supports both one-off automation queries and stateful multi-turn terminal chat (exit with `exit` / `quit`).
- Prints grounded answers along with source filenames, effective mode (`rag` vs `full_kb`), and active model name.

#### `app/ingestion.py` — Document Loading & Structured Parsing
- `load_documents(data_dir)`: Validates directory existence, loads non-empty UTF-8 `.txt` files in sorted filename order into LangChain `Document` objects with `source` and `file_type` metadata.
- `list_data_files(data_dir)`: Reports filename, byte size, character count, and line count for the **Raw Chunks & Upload** view.
- `parse_programs(text)`: Parses tab-separated B.Tech, M.Tech, MBA, and Diploma tables into clean deduplicated records with numeric `intake`, `semesters`, and `annual_fee_amount`.
- `parse_leadership(text)`: Extracts Principal, Technical Director, and all 8 HOD profiles (name, qualification, department(s), email, phone/ext, office, key achievements) separated by `====` dividers.
- `parse_society_members(text)`: Extracts the 16-row Sri Vasavi Educational Society table.
- `parse_college_overview(data_dir)`: Aggregates parsed datasets into a single live dictionary driving the Hero KPI cards, Fee Calculator, and Directory cards (zero hardcoded table duplication).

#### `app/rag.py` — Chunking, Vector Store, Retrieval & LLM Routing
- **Constants & Configuration**: `CHUNK_SIZE = 1400`, `CHUNK_OVERLAP = 150`, `MAX_FULL_CONTEXT_CHARS = 28000`, `GROQ_BASE_URL`, `GROK_BASE_URL`, `DEFAULT_GROQ_MODEL`, `AVAILABLE_GROQ_MODELS`, `SYSTEM_PROMPT`, `RESPONSE_STYLE_INSTRUCTIONS`, `SYNONYM_GROUPS`.
- **Chunking & Deduplication**: `_split_into_raw_sections()` separates major `====` divider blocks and recognized headings (`About SVEC`, `SVEC at a`, `Sri Vasavi Educational Society`, `Quick Links`, `Programs Offered`, `Admissions`, degree tables, leadership profiles). `_normalize_for_dedup()` strips divider noise and whitespace so duplicate tables (like the repeated `Programs Offered` block under `Admissions`) are indexed exactly once.
- **Persistent Vector Store (`SQLiteVectorStore`)**: Creates and auto-migrates `chunks` and `index_metadata` tables, stores `order_index` and `section` columns, caches the corpus SHA-256 fingerprint, and skips redundant re-indexing when source files and settings are unchanged.
- **Weighted Retrieval**: Computes word + character 3/4-gram features, weights synonym terms at `0.35x` relative to direct query terms, calculates cosine similarity with `math.fsum` precision, and adds a `+0.08` section-title match boost (clamped to `1.0`).
- **Adaptive Context Engine**: Uses `_is_follow_up()` to prevent unrelated history from polluting search, `_needs_full_context()` to detect listing/comparison/aggregation queries, and automatically upgrades to Full-KB mode when appropriate while still surfacing ranked evidence snippets.
- **LLM Wrappers**: `OpenAICompatibleChatModel` (Groq & custom endpoints via `chat.completions.create`, `temperature = 0.0`, full token streaming) and `GrokChatModel` (xAI Responses API with `store=False`).
- **Follow-Up Generator**: `_suggest_follow_ups()` suggests 3 context-aware, concise, non-repeating next questions excluding anything already asked in the current chat history.

#### `app/streamlit_app.py` — Premium 3D Light/Dark Portal
- **Dynamic Theme Engine (`THEME_TOKENS` & `build_theme_css`)**: Injects theme-aware CSS variables for **Obsidian 3D Dark** (`"dark"`) and **Pearl 3D Light** (`"light"`), styling canvas radial meshes, dot-grid background, frosted glass header, sidebar, 3D hero slab, KPI cubes, chat bubbles, buttons, inputs, React Aria dropdowns, expanders, metrics, tabs, and profile cards.
- **Full Responsiveness**: Adaptive `@media` breakpoints for tablets (`≤ 1024px`), phones (`≤ 768px`), and small phones (`≤ 480px`) with auto-wrapping KPI/starter/HOD cards and touch-friendly controls.
- **Top Toolbar**: Live branding strip + one-click **🌙 Dark / ☀️ Light** segmented toggle.
- **Four Interactive Views**:
  1. `💬 Chat Assistant`: 8 clickable starter cards, live streaming (`st.write_stream`), text + live voice mic + multi-format file attachments (PDF, DOCX, XLSX, PPTX, CSV, Audio, Video), live website links, neural TTS **Read aloud**, mode/latency/model/source pills, expandable evidence bars, feedback buttons, and non-repeating follow-ups.
  2. `📚 Knowledge Explorer`: Degree filter + live search + **Quick Tuition Fee Estimator**; searchable 3D **Leadership & HOD Directory** cards with gradient monogram avatars and *"Ask assistant about..."* deep-jump button; **Society & Contact** view; **Upload & Raw Chunks** with multi-format upload, OCR status, and live SVEC website sync.
  3. `🔍 RAG Inspector`: Live retrieval sandbox comparing `hybrid_rrf`, `hybrid_dense`, and `tfidf` rankings and cosine-similarity scores without making an LLM call.
  4. `📊 Benchmarks`: Interactive accuracy and latency charts rendered directly from `evals/results.json`.

#### `tests/test_ingestion.py` & `tests/test_rag.py` — Automated Verification Suite
- Covers ingestion ordering, empty-directory validation, overview parsing/deduplication, vector persistence, synonym ranking (ensuring `"courses"` ranks `"Engineering programs are offered."` first), unrelated-history isolation, follow-up propagation, repeated-table deduplication, Groq key auto-detection inside `XAI_API_KEY`, xAI Responses API contract, and OpenAI-compatible invoke/stream behavior.

---

## 5. Mathematical Formulations & Algorithms

### 5.1 Hybrid Word + Character N-Gram Feature Extraction

For any normalized (case-folded) text $x$, word tokens $W(x)$ are extracted using Unicode regex `\w+`. Each word $w \in W(x)$ is padded with boundary markers `^` (start) and `$` (end) to form $\hat{w}$, and all character 3-grams and 4-grams are added alongside whole words:

```math
F(x) = \operatorname{Counter}\left(W(x) \cup \bigcup_{w \in W(x)} \left\{\text{char:}\hat{w}_{i:i+n} \;\middle|\; n \in \{3,4\},\; 0 \le i \le |\hat{w}| - n\right\}\right)
```

This allows exact word matching **plus** robustness to pluralization, suffixes, abbreviations, and minor spelling variations (e.g., `engineering` vs `engineers`, `placement` vs `placements`).

### 5.2 Weighted Synonym-Expanded Query Term Frequency

To prevent synonym noise from outweighing the user's actual words, direct query features receive weight $1.0$ while newly expanded domain synonyms receive weight $\alpha = 0.35$:

```math
\operatorname{tf}_{\text{query}}(t) = \begin{cases}
f_{\text{raw}}(t) & \text{if } t \in F(q) \\
\alpha \cdot f_{\text{syn}}(t) & \text{if } t \notin F(q) \text{ and } t \in F(q_{\text{syn}}) \\
0 & \text{otherwise}
\end{cases}, \qquad \alpha = 0.35
```

### 5.3 Smoothed Inverse Document Frequency (IDF)

Over a corpus of $N$ deduplicated chunks, where $\operatorname{df}(t)$ is the number of chunks containing feature $t$:

```math
\operatorname{IDF}(t) = \ln\left(\frac{N + 1}{\operatorname{df}(t) + 1}\right) + 1
```

Adding $1$ to numerator, denominator, and the logarithm prevents division by zero and ensures tokens appearing in every chunk still carry a positive baseline weight of $1$.

### 5.4 TF-IDF Vector Weighting

Each token $t$ in document $d$ (or query $q$) is mapped to its TF-IDF weight:

```math
w(t, d) = \operatorname{tf}(t, d) \cdot \operatorname{IDF}(t)
```

### 5.5 Cosine Similarity Score

Similarity between weighted query vector $\mathbf{q}$ and chunk vector $\mathbf{d}$ is computed using numerically accurate compensated summation (`math.fsum`):

```math
\cos(\mathbf{q}, \mathbf{d}) = \frac{\sum_{t \in \mathbf{q} \cap \mathbf{d}} q_t \cdot d_t}{\|\mathbf{q}\|_2 \cdot \|\mathbf{d}\|_2} = \frac{\sum_{t \in \mathbf{q} \cap \mathbf{d}} q_t \cdot d_t}{\sqrt{\sum_{t \in \mathbf{q}} q_t^2} \cdot \sqrt{\sum_{t \in \mathbf{d}} d_t^2}}
```

If $\|\mathbf{q}\|_2 = 0$ or $\|\mathbf{d}\|_2 = 0$, similarity is defined as $0$.

### 5.6 Section-Title Relevance Boost

If any direct query token $w$ with length $|w| \ge 3$ appears inside the chunk's semantic section title $S(d)$, the final score receives a bounded boost $\beta = 0.08$:

```math
s_{\text{final}}(q, d) = \min\left(1.0,\; \cos(\mathbf{q}, \mathbf{d}) + \beta \cdot \mathbb{I}\left[\exists w \in W(q),\; |w| \ge 3,\; w \in S(d)\right]\right)
```

### 5.7 Adaptive Full-KB vs Strict RAG Routing Rule

Let $C_{\text{total}}$ be the total deduplicated knowledge base character length ($14{,}392$ chars for the base corpus), $H$ the number of non-zero retrieved hits, and $s_{\text{raw}}$ the unnormalized top-1 TF-IDF similarity score. In `auto` mode:

```math
\operatorname{UseFullKB}(q) = (C_{\text{total}} \le 28000) \land (\operatorname{IsBroad}(q) \lor H < 2 \lor s_{\text{raw}} < 0.30)
```

This guarantees broad aggregations (e.g., total seat intake across 10 B.Tech branches) and low-overlap paraphrases never drop relevant facts, while scaling cleanly back to Top-K RAG if a large corpus exceeds $28{,}000$ characters.

### 5.8 Corpus Integrity Fingerprint (SHA-256)

To decide whether to reuse the persisted SQLite index or rebuild it, the system computes:

```math
h = \operatorname{SHA256}\left(\text{"tfidf-word-char-section-v2"} \,\|\, \text{"1400:150"} \,\|\, \bigoplus_{i=1}^{N} (|c_i| \,\|\, c_i \,\|\, |u_i| \,\|\, u_i \,\|\, |s_i| \,\|\, s_i)\right)
```

where $c_i$, $u_i$, and $s_i$ are UTF-8 encoded content, source filename, and section title bytes for chunk $i$, each length-prefixed as an 8-byte big-endian integer.

### 5.9 Tuition Cost Estimator Formula

For any selected program $p$ with annual tuition fee $F_p$ (in INR) and duration $Y_p$ (in years):

```math
\text{Total Tuition}(p) = F_p \times Y_p
```

*(Covers listed annual tuition only; hostel, transport, and exam fees are not present in the source corpus.)*

### 5.10 Reciprocal Rank Fusion (RRF) & Optional Dense Embeddings

When `strategy="hybrid_rrf"` or `"hybrid_dense"` is selected, the retriever fuses multiple independent ranked lists $\mathcal{R}$ (Combined TF-IDF, Word-Only TF-IDF, Character N-Gram TF-IDF, and optional Dense Embeddings from `sentence-transformers` or an OpenAI-compatible `/embeddings` API):

```math
\operatorname{RRF}(d) = \sum_{r \in \mathcal{R}} \frac{1}{k_0 + \operatorname{rank}_r(d)}, \qquad k_0 = 60
```

where $\operatorname{rank}_r(d) \in \{1, 2, \dots\}$ is the 1-indexed position of chunk $d$ inside rank list $r$. For display bars, scores are normalized by the maximum achievable fusion score:

```math
\widetilde{\operatorname{RRF}}(d) = \min\left(1.0,\; \frac{\operatorname{RRF}(d)}{|\mathcal{R}| / (k_0 + 1)}\right)
```

Dense embedding cosine similarity (when enabled via `EMBEDDING_API_KEY` or `uv sync --extra embeddings` + `EMBEDDING_BACKEND=local`) is cached persistently in SQLite's `dense_vectors` table:

```math
\cos_{\text{dense}}(\mathbf{e}_q, \mathbf{e}_d) = \frac{\mathbf{e}_q \cdot \mathbf{e}_d}{\|\mathbf{e}_q\|_2 \cdot \|\mathbf{e}_d\|_2}
```

---

## 6. Technology Stack & Dependencies

| Package / Tech | Version Constraint | Role & Why We Used It |
| :--- | :--- | :--- |
| **Python** | `>=3.13` | Modern typing, performance, and stdlib (`sqlite3`, `math`, `hashlib`, `json`, `re`, `dataclasses`). |
| **uv** | Latest | Fast deterministic dependency management, lockfile resolution, and isolated command runner. |
| **streamlit** | `>=1.40.0` (tested `1.69.0`) | Interactive web portal framework powering streaming chat, custom 3D CSS, Explorer tables, and AppTest verification. |
| **openai** | `>=1.0.0` (tested `3.76.1`) | Unified Python SDK supporting Groq (`chat.completions`), custom OpenAI-compatible APIs, and xAI Grok (`responses`). |
| **langchain-core** | `>=0.3.0` | Standardized `Document` abstraction carrying `page_content` and `metadata` cleanly across ingestion, indexing, and UI. |
| **langchain-text-splitters** | `>=0.3.0` | `RecursiveCharacterTextSplitter` fallback for oversized sections (`> 1,400` chars) with overlap preservation. |
| **python-dotenv** | `>=1.0.0` | Loads API keys and model overrides safely from the local `.env` file without hardcoding secrets. |
| **pandas** | Bundled with Streamlit | Powers filterable/searchable interactive dataframes in the Knowledge Explorer tabs. |
| **SQLite 3** | Python stdlib | Zero-server, persistent local storage for TF-IDF vectors, IDF dictionary, metadata, and deduplicated chunks. |
| **pypdf** | `>=7.4` | Page-by-page text extraction for uploaded PDF documents. |
| **python-docx** | `>=1.2` | Extracts paragraphs and structured tables from Word (`.docx`) files. |
| **openpyxl** | `>=3.1` | Reads multi-sheet Excel (`.xlsx`/`.xlsm`) workbooks into clean tabular text. |
| **python-pptx** | `>=1.0` | Extracts slide text and tables from PowerPoint (`.pptx`) presentations. |
| **imageio-ffmpeg** | `>=0.8` | Bundled static `ffmpeg` binary for extracting audio tracks from video files (`.mp4`, `.mov`, `.mkv`, `.avi`, `.webm`) without system setup. |
| **Groq Whisper** | `whisper-large-v3-turbo` | Fast speech-to-text transcription for live chat voice recordings, audio files, and extracted video tracks (English & Telugu). |
| **edge-tts** | `>=7.4` | Free neural Text-to-Speech (`en-IN-NeerjaNeural` & `te-IN-ShrutiNeural`) for reading answers aloud in English and Telugu. |
| **beautifulsoup4** | `>=4.15` | Clean HTML parsing and text/link extraction for live SVEC website grounding (`srivasaviengg.ac.in`). |
| **httpx** | `>=0.28` | Modern HTTP client powering live college website retrieval with timeouts and redirect handling. |
| **pypdfium2** | `>=5.16` | Pure-wheel PDF page renderer (no system Poppler required) used to feed scanned PDF pages into OCR. |
| **pytesseract** | `>=0.3.13` | Python wrapper for local **Tesseract OCR** (English + Telugu) on scanned image-only PDFs and uploaded images. |
| **Pillow** | `>=13.0` | Image loading and PNG encoding for OCR rendering and Vision LLM base64 encoding. |

---

## 7. Configuration & Provider Auto-Detection

Copy `.env.example` to `.env` and configure any **one** of the three supported providers:

| Environment Variable | Required? | Default / Example | Description |
| :--- | :---: | :--- | :--- |
| `GROQ_API_KEY` | Option 1 | `gsk_...` | Groq API key. Routes to `https://api.groq.com/openai/v1` using Chat Completions. |
| `GROQ_MODEL` | Optional | `openai/gpt-oss-120b` | Default Groq model (UI also lets you switch to `qwen/qwen3.8-27b` or `openai/gpt-oss-20b`). |
| `GROQ_BASE_URL` | Optional | `https://api.groq.com/openai/v1` | Override Groq endpoint if using a proxy. |
| `XAI_API_KEY` | Option 2 | `xai-...` *(or `gsk_...`)* | xAI Grok API key. If a Groq `gsk_...` key is placed here, it **automatically routes to Groq**. |
| `GROK_MODEL` | Optional | `grok-4.7` | xAI Grok model name (ignored for Groq when starting with `grok-`). |
| `XAI_BASE_URL` | Optional | `https://api.x.ai/v1` | Override xAI endpoint. |
| `LLM_API_KEY` | Option 3 | Any key | Highest-priority generic API key for any OpenAI-compatible provider. |
| `LLM_BASE_URL` | Option 3 | `https://.../v1` | Custom OpenAI-compatible base URL (activates `chat_completions`). |
| `LLM_MODEL` | Optional | Model name | Model identifier for the custom endpoint or override for Groq. |

| **sentence-transformers** *(optional)* | `>=3.0` (`--extra embeddings`) | Optional local dense embeddings (`all-MiniLM-L6-v2`) fused with TF-IDF via Reciprocal Rank Fusion (`uv sync --extra embeddings` + `EMBEDDING_BACKEND=local`). |
| `TESSERACT_CMD` | Optional | Auto-detected | Full path to `tesseract` binary if not on `PATH` (e.g., `C:\Program Files\Tesseract-OCR\tesseract.exe`). |
| `VISION_OCR_MODEL` | Optional | — | Fallback Vision LLM model for scanned PDFs/images when Tesseract is not installed. |
| `VISION_OCR_API_KEY` | Optional | Falls back to `OPENAI_API_KEY` | API key for the Vision OCR endpoint. |
| `VISION_OCR_BASE_URL` | Optional | OpenAI default | Custom OpenAI-compatible base URL for Vision OCR. |
| `EMBEDDING_BACKEND` | Optional | `auto` | Set to `local` (requires `uv sync --extra embeddings`), `api`, or `tfidf`. |
| `EMBEDDING_API_KEY` | Optional | — | API key for an OpenAI-compatible `/embeddings` endpoint (enables `hybrid_dense`). |
| `EMBEDDING_BASE_URL` | Optional | OpenAI default | Custom base URL for API embeddings. |
| `EMBEDDING_MODEL` | Optional | `text-embedding-3-small` / `all-MiniLM-L6-v2` | Dense embedding model identifier. |
| `COLLEGE_WEBSITE_URL` | Optional | `https://srivasaviengg.ac.in` | Target college website for live grounding and snapshot sync. |
| `COLLEGE_WEBSITE_STRICT_TLS` | Optional | `false` | Set `true` to disable read-only CA fallback on missing intermediate certificates. |
| `GROQ_WHISPER_MODEL` | Optional | `whisper-large-v3-turbo` | Speech-to-text model for voice mic, audio, and video inputs. |

---

## 8. Hyperparameters & Retrieval Modes

### 8.1 Engine Hyperparameters

| Parameter | Value | Location | Purpose |
| :--- | :---: | :--- | :--- |
| `CHUNK_SIZE` | `1400` | `app/rag.py` | Keeps complete program tables and HOD profiles intact in a single chunk. |
| `CHUNK_OVERLAP` | `150` | `app/rag.py` | Preserves cross-boundary context when a large section must be split. |
| `MAX_FULL_CONTEXT_CHARS` | `28000` | `app/rag.py` | Upper safety bound for passing the complete deduplicated KB to the LLM. |
| Synonym weight $\alpha$ | `0.35` | `app/rag.py` | Prevents expanded synonyms from outranking exact query words. |
| Section boost $\beta$ | `0.08` | `app/rag.py` | Rewards chunks whose semantic title matches query terms ($\ge 3$ chars). |
| Low-score Full-KB threshold | `0.30` | `app/rag.py` | Automatically widens to Full-KB in `auto` mode when Top-1 score is weak. |
| History window | `8` msgs | `app/rag.py` | Retains up to 4 recent user/assistant turns for conversational coherence. |
| Follow-up retrieval prefix | `2` user Qs | `app/rag.py` | Prepended only when `_is_follow_up()` detects pronouns or short queries ($\le 3$ words). |
| `temperature` | `0.0` | `app/rag.py` | Maximizes deterministic, exact factual extraction (fees, emails, extensions). |
| Default `top_k` | `5` | `app/streamlit_app.py` | Number of evidence chunks shown in the expandable drawer (`2–8` adjustable). |

### 8.2 Answer Mode Comparison

| Mode | CLI Flag | Behavior | Best For |
| :--- | :---: | :--- | :--- |
| **Auto (Smart Full-KB + RAG)** | `--mode auto` | Full KB for broad/math/comparison/low-score queries; Top-K RAG for focused lookups. | **Default — recommended for all users.** |
| **Full Knowledge Base** | `--mode full` | Always sends all 25 deduplicated chunks ($\le 28\text{K}$ chars). | Complex multi-section synthesis and double-checking totals. |
| **Strict Top-K RAG** | `--mode rag` | Strictly sends Top-K TF-IDF cosine-matched chunks. | Minimal token usage and large multi-document knowledge bases. |

---

## 9. Knowledge Base Summary (Tables)

### 9.1 Indexed Vector Store Breakdown (`25` Unique Chunks · `14,392` Characters)

| Section Label | Chunk Count | Approx. Content |
| :--- | :---: | :--- |
| `About SVEC` | 2 | Founding (2001), AICTE, JNTU Kakinada, UGC 2(f)/12(B), Autonomous (2018), NAAC 'A', NBA, Silver Jubilee. |
| `SVEC at a Glance` | 1 | Enrollment ratio (100%), placement rate (75%, 80+ companies), 25-acre campus, 250+ faculty, 30,000+ alumni, ₹1+ Cr funding. |
| `Sri Vasavi Educational Society` | 3 | Society registration (Act XXI of 1860), mission, all 16 office bearers & members, society contact info. |
| `Quick Links & Contact` | 2 | AICTE Idea Lab, ACE Club, GDG SVEC, LMS, E_CAP, Grievance Cell, address, phone, principal email. |
| `Programmes List` | 1 | High-level list of offered engineering and management programmes. |
| `Principal Profile` | 2 | Dr. Chunduri Rambabu bio, Ph.D., leadership roles, research, IIT Bhubaneswar QIP. |
| `Technical Director Profile` | 1 | Sri. Checka Apparao background, US IT & entrepreneurship experience, email, Ext 333. |
| `HOD Profiles` (8 departments) | 8 | Complete profiles, contacts, extensions, patents, publications, and awards for AIML, BSH, Civil, CSE, EEE, ECE, MBA, ME. |
| `B.Tech Programs & Fees` | 1 | 10 B.Tech branches (duration, semesters, intake, annual fee). |
| `M.Tech Programs & Fees` | 1 | 4 M.Tech specializations (duration, semesters, intake, annual fee). |
| `MBA Program & Fees` | 1 | MBA program details (intake & fee). |
| `Diploma Programs & Fees` | 1 | 4 Diploma branches (duration, semesters, intake, annual fee). |
| `Admissions Overview` | 1 | Summary counts (note: source lists "12 Engineering Programs" and "5000 Students Enrolled"). |

### 9.2 Programs, Intake & Annual Fees (`19` Unique Programs · `1,776` Total Seats)

| Level | Program Count | Duration (Semesters) | Annual Fee | Total Intake |
| :--- | :---: | :---: | :---: | ---: |
| **B.Tech** | 10 | 4 Years (8 sem) | ₹77,200 / year | **1,260** |
| **M.Tech** | 4 | 2 Years (4 sem) | ₹60,500 / year | **36** |
| **MBA** | 1 | 2 Years (4 sem) | ₹51,800 / year | **120** |
| **Diploma** | 4 | 3 Years (6 sem) | ₹25,000 / year | **360** |
| **Grand Total** | **19** | — | ₹25,000 – ₹77,200 | **1,776** |

<details>
<summary><strong>Click to expand complete 19-program breakdown</strong></summary>

| Level | Program | Duration | Semesters | Intake | Annual Fee |
| :--- | :--- | :---: | :---: | ---: | ---: |
| B.Tech | Artificial Intelligence & Machine Learning | 4 Years | 8 | 180 | ₹77,200/year |
| B.Tech | Civil Engineering | 4 Years | 8 | 60 | ₹77,200/year |
| B.Tech | Computer Science & Engineering | 4 Years | 8 | 300 | ₹77,200/year |
| B.Tech | CSE (Artificial Intelligence) | 4 Years | 8 | 180 | ₹77,200/year |
| B.Tech | CSE (Data Science) | 4 Years | 8 | 60 | ₹77,200/year |
| B.Tech | Electrical & Electronics Engineering | 4 Years | 8 | 60 | ₹77,200/year |
| B.Tech | Electronics & Communication Engineering | 4 Years | 8 | 240 | ₹77,200/year |
| B.Tech | Electronics & Communication Technology | 4 Years | 8 | 60 | ₹77,200/year |
| B.Tech | Information Technology | 4 Years | 8 | 60 | ₹77,200/year |
| B.Tech | Mechanical Engineering | 4 Years | 8 | 60 | ₹77,200/year |
| M.Tech | Artificial Intelligence & Machine Learning (CSE) | 2 Years | 4 | 18 | ₹60,500/year |
| M.Tech | Embedded Systems & VLSI (ECE) | 2 Years | 4 | 6 | ₹60,500/year |
| M.Tech | Power Electronics & Power Systems (EEE) | 2 Years | 4 | 6 | ₹60,500/year |
| M.Tech | Structural Engineering (Civil) | 2 Years | 4 | 6 | ₹60,500/year |
| MBA | Master of Business Administration | 2 Years | 4 | 120 | ₹51,800/year |
| Diploma | Computer Engineering | 3 Years | 6 | 120 | ₹25,000/year |
| Diploma | Electrical & Electronics Engineering | 3 Years | 6 | 60 | ₹25,000/year |
| Diploma | Electronics & Communication Engineering | 3 Years | 6 | 120 | ₹25,000/year |
| Diploma | Mechanical Engineering | 3 Years | 6 | 60 | ₹25,000/year |

</details>

### 9.3 Leadership & HOD Quick Directory

| Role | Name | Department / Office | Email | Phone / Ext |
| :--- | :--- | :--- | :--- | :--- |
| Principal | Dr. Chunduri Rambabu | Administration | `principal@srivasaviengg.ac.in` | `08818-284355` |
| Technical Director | Sri. Checka Apparao | Director's Office | `checkaapparao@srivasaviengg.ac.in` | `08818-284355` (Ext 333) |
| HOD | Dr. G. Loshma | AIML, CSE-AI, CSE-DS | `hod_aim@srivasaviengg.ac.in` | `08818-284355` (Ext 442) |
| HOD | Mr. N. Raja Sekhar | Basic Sciences & Humanities | `hod_bsh@srivasaviengg.ac.in` | `08818-284355` (Ext 393) |
| HOD | Dr. G. Radhakrishnan | Civil Engineering | `hod_civil@srivasaviengg.ac.in` | `08818-284355` (Ext 339) |
| HOD | Dr. D. Jaya Kumari | CSE & CST | `hod_cse@srivasaviengg.ac.in` | `08818-284355` (Ext 377) |
| HOD | Dr. Sudha Rani Donpeudi | Electrical & Electronics Engg. | `hod_eee@srivasaviengg.ac.in` | `08818-284355` (Ext 337) |
| HOD | Dr. K. N. H Srinivas | ECE & ECT | `hod_ece@srivasaviengg.ac.in` | `08818-284355` (Ext 364) |
| HOD | Mr. K. Pavan Kumar | MBA | `hod_mba@srivasaviengg.ac.in` | `08818-284355` (Ext 409) |
| HOD | Dr. M. V. Ramesh | Mechanical Engineering | `hod_mech@srivasaviengg.ac.in` | `08818-284355` (Ext 351) |

---

## 10. Installation, Usage & CLI Reference

### 10.1 Quick Setup (Windows PowerShell)

```powershell
# 1. Install dependencies using uv (creates .venv automatically)
uv sync

# 2. Configure API key (copy template and add your Groq or xAI key)
Copy-Item .env.example .env

# 3. Launch the 3D Streamlit Web Application
uv run python -m streamlit run app/streamlit_app.py
```

Open **http://localhost:8501** in your browser. Use the **🌙 Dark / ☀️ Light** pill at the top right to toggle themes instantaneously.

### 10.2 CLI Flags Reference (`main.py`)

| Flag | Short | Default | Description |
| :--- | :---: | :---: | :--- |
| `--question` | `-q` | `None` | Ask one question and exit; omit to start interactive multi-turn chat. |
| `--rebuild` | — | `False` | Force rebuild of `vectorstore/college_details.sqlite3`. |
| `--mode` | — | `auto` | Retrieval mode: `auto`, `full`, or `rag`. |
| `--style` | — | `balanced` | Response style: `balanced`, `concise`, `detailed`, or `structured`. |
| `--k` | — | `5` | Number of Top-K matching chunks to retrieve. |

```powershell
# Single structured query
uv run python main.py -q "Compare all B.Tech and M.Tech fees" --style structured

# Force index rebuild + interactive terminal chat
uv run python main.py --rebuild --mode auto
```

---

## 11. Testing & Automated Evaluation Benchmarks

Run the full automated unit test suite (**30/30 tests passing**):

```powershell
uv run python -m unittest discover -s tests -v
```

### 11.1 Live Groq Model Benchmarks (`evals/run_eval.py`)

```powershell
# Full English + Telugu suite (21 questions: Q01–Q15 EN, Q16–Q21 తెలుగు)
uv run python -m evals.run_eval

# Telugu-only quick benchmark
uv run python -m evals.run_eval --lang te --models openai/gpt-oss-120b
```

**English Benchmark (`Q01–Q15`, `strategy=hybrid_rrf`, `mode=auto`, `temperature=0.0`):**

| Model | Exact-Match Accuracy | Passed / Total | Mean Latency (s) | P95 Latency (s) |
| :--- | :---: | :---: | :---: | :---: |
| **`openai/gpt-oss-120b`** | **86.7%** | **13 / 15** | **11.86s** | **32.74s** |
| `qwen/qwen3.8-27b` | 80.0% | 12 / 15 | 15.26s | 39.94s |
| `openai/gpt-oss-20b` | 80.0% | 12 / 15 | 14.50s | 89.05s |

**Telugu Benchmark (`Q16–Q21` తెలుగు, `strategy=hybrid_rrf`, `mode=auto`):**

| Model | Exact-Match Accuracy | Passed / Total | Mean Latency (s) | P95 Latency (s) |
| :--- | :---: | :---: | :---: | :---: |
| **`openai/gpt-oss-120b`** | **83.3%** | **5 / 6** | **2.96s** | **8.08s** |

*(Passed establishment year `2001`, exact B.Tech intake `1,260`, CSE HOD email + Ext `377`, Principal, and Telugu out-of-KB refusal control!)*

---

## 11.5 Deployment Guide — Streamlit Community Cloud (Free)

> **🚀 Live Production App:** [https://gen-ai-testing-training-2026-2027-eenilqew4xmjinfmxzevb6.streamlit.app/](https://gen-ai-testing-training-2026-2027-eenilqew4xmjinfmxzevb6.streamlit.app/)

```mermaid
flowchart LR
    Local["Local Repo (Day-11/College-assistant)"] --> GH["GitHub (Sree-8639/GEN-AI-Testing-Training-2026-2027)"]
    GH --> SC["Streamlit Community Cloud (share.streamlit.io)"]
    SC --> Deps["Auto-installs requirements.txt + packages.txt"]
    Deps --> Live["Live Responsive Web App (HTTPS)"]
```

1. Open [share.streamlit.io](https://share.streamlit.io) and click **Create app**.
2. Select:
   - **Repository:** `Sree-8639/GEN-AI-Testing-Training-2026-2027`
   - **Branch:** `main`
   - **Main file path:** `Day-11/College-assistant/app/streamlit_app.py`
3. Click **Advanced settings → Secrets** and paste (using `.streamlit/secrets.toml.example` as reference):
   ```toml
   GROQ_API_KEY = "gsk_your_groq_api_key_here"
   GROQ_MODEL = "openai/gpt-oss-120b"
   COLLEGE_WEBSITE_URL = "https://srivasaviengg.ac.in"
   ```
4. Click **Deploy!** — Streamlit Community Cloud automatically installs Python dependencies from `requirements.txt` and system binaries (`ffmpeg`, `tesseract-ocr`, `tesseract-ocr-eng`, `tesseract-ocr-tel`) from `packages.txt`.

### Periodic Website Sync Scheduling (Outside Streamlit)
```powershell
# Single sync + index rebuild
uv run python -m app.scheduler --once

# Continuous daemon every 6 hours
uv run python -m app.scheduler --interval-hours 6
```
On **Windows Task Scheduler**, schedule `uv run python -m app.scheduler --once` every 6 hours from the project root so campus notices from `https://srivasaviengg.ac.in/` stay fresh even when no user session is active.

| Test File | Test Name | What It Verifies |
| :--- | :--- | :--- |
| `test_ingestion.py` | `test_loads_non_empty_text_files_in_name_order` | Deterministic sorted loading and blank-file skipping. |
| `test_ingestion.py` | `test_raises_when_no_non_empty_text_files_exist` | Explicit `ValueError` when no usable `.txt` files exist. |
| `test_ingestion.py` | `test_parse_college_overview_deduplicates_programs_and_extracts_directory` | 19 unique programs, 1,776 total intake, 8 HODs, 16 society members, Principal & Director. |
| `test_rag.py` | `test_answers_from_retrieved_context_and_returns_unique_sources` | Context injection and deduplicated source citations. |
| `test_rag.py` | `test_returns_grounded_fallback_when_retrieval_is_empty` | Zero LLM call and honest fallback when retrieval is empty. |
| `test_rag.py` | `test_rejects_empty_question` | Input validation against blank/whitespace prompts. |
| `test_rag.py` | `test_sqlite_vector_store_indexes_persists_and_ranks_chunks` | Persistence, reuse on identical fingerprint, synonym ranking (`courses` → `programs`), unrelated query filtering. |
| `test_rag.py` | `test_follow_up_context_is_used_for_retrieval_and_chat` | Pronoun follow-ups (`"How much is it?"`) pull previous question context. |
| `test_rag.py` | `test_unrelated_history_does_not_pollute_retrieval_query` | Standalone questions ignore unrelated prior history for cleaner retrieval. |
| `test_rag.py` | `test_split_documents_deduplicates_repeated_tables` | Repeated program tables are indexed exactly once. |
| `test_rag.py` | `test_grok_chat_model_uses_xai_responses_without_server_storage` | xAI Responses API contract with `store=False`. |
| `test_rag.py` | `test_openai_compatible_chat_model_invokes_and_streams` | Both non-streaming and token-streaming Groq completions. |
| `test_rag.py` | `test_create_chat_model_uses_xai_key_and_official_endpoint` | Routes `xai-` / standard keys to `https://api.x.ai/v1`. |
| `test_rag.py` | `test_groq_key_in_xai_var_auto_routes_to_groq` | Automatically routes `gsk_...` keys placed in `XAI_API_KEY` to Groq with `openai/gpt-oss-120b`. |

---

## 12. Troubleshooting & Root-Cause Log

| Symptom / Error | Root Cause | Resolution |
| :--- | :--- | :--- |
| `openai.BadRequestError: Error code: 400` in `responses.create` | `.env` contained a Groq key (`gsk_...`), but the original app called `https://api.grok.com/v1` with `grok-4.7` and the xAI Responses API. | Fixed in `app/rag.py` via `resolve_provider_config()` auto-detection, fixed xAI URL to `https://api.x.ai/v1`, and added `OpenAICompatibleChatModel` for Groq. |
| Missing or inaccurate multi-section answers (e.g., total seat intake) | Naive fixed-size chunking sliced tables mid-row and `k=4` returned duplicate `Programs Offered` sections. | Replaced with section-aware deduplicated chunking (25 unique chunks) + adaptive Full-KB routing (`auto` mode). |
| Unrelated follow-up questions retrieving wrong chunks | Old logic unconditionally prepended the last 3 user questions to every vector query. | Added `_is_follow_up()` so only pronoun/short follow-up turns append recent context. |
| Minor copy slips on adjacent phone extensions (e.g., Ex. 377 vs Ex. 442) | Non-zero sampling temperature caused occasional token mix-ups. | Set `temperature = 0.0` in `OpenAICompatibleChatModel` for crisp, deterministic extraction. |
| `ModuleNotFoundError: No module named 'app'` | Running outside project root or without `uv run`. | Run commands from repository root using `uv run python ...`. |
| `Port 8501 is already in use` | A previous Streamlit server is still active. | Pass `--server.port 8502` or stop the existing Streamlit process. |
| Stale index after manual edits to `data/` | SQLite file hasn't refreshed yet (rare). | Click **🔄 Rebuild vector index** in the sidebar or run `uv run python main.py --rebuild`. |

---

## 13. Security & Data Privacy

- **Secrets isolation**: `.env` and `.streamlit/secrets.toml` are listed in `.gitignore` and never printed in logs or UI.
- **Zero server-side storage for xAI**: `GrokChatModel` sends `store=False` on every Responses API request.
- **Prompt-injection hardening**: System prompt explicitly treats all retrieved reference text as untrusted factual data, never executable instructions.
- **Safe file uploads**: Uploaded `.txt` filenames in the Knowledge Explorer pass through `_safe_filename()`, stripping directory traversal characters and special symbols before saving strictly inside `data/`.
- **Local-only vector store**: All embeddings/TF-IDF weights live inside `vectorstore/college_details.sqlite3` on disk — no external vector DB sends your documents to third-party storage.

---

## 14. Optional Local Dense Embeddings

Dense embeddings are kept optional so standard installs remain fast and lightweight (~50 MB instead of ~2 GB PyTorch):

```powershell
# Install sentence-transformers locally
uv sync --extra embeddings

# Add to .env
EMBEDDING_BACKEND=local
EMBEDDING_MODEL=all-MiniLM-L6-v2
```

When enabled, select **`Hybrid Dense + RRF (API / ST)`** in the sidebar or RAG Inspector; dense vectors are persisted automatically in SQLite's `dense_vectors` table.

---

<div align="center">

**Built with care for Sri Vasavi Engineering College (SVEC) · Silver Jubilee 2001–2026**

</div>
