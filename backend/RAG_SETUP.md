# RAG System Setup Guide — My Emotional Buddy

This document explains how to configure and verify the complete RAG (Retrieval-Augmented Generation) system.

## Architecture Overview

```
Flutter app → Firebase Auth → FastAPI /api/rag/chat
  → Embed user query (Gemini gemini-embedding-001, 768 dims)
  → MongoDB Atlas Vector Search over diary_chunks collection
  → Construct context-aware prompt
  → Call Gemini LLM (gemini-2.5-flash)
  → Return answer + source references
```

## Files Created/Modified

### New backend files:
| File | Purpose |
|------|---------|
| `config.py` | Centralized env configuration for RAG |
| `embedding_service.py` | Gemini embedding generation (768-dim vectors) |
| `chunking_service.py` | Text chunking with configurable size/overlap |
| `retrieval_service.py` | MongoDB Atlas Vector Search retrieval |
| `prompt_service.py` | RAG prompt construction (untrusted data handling) |
| `llm_service.py` | Gemini LLM provider abstraction |
| `indexing_service.py` | Chunk creation + embedding indexing |
| `index_entries.py` | CLI backfill script for existing entries |
| `test_rag.py` | Automated tests (auth, retrieval, generation, isolation) |
| `RAG_SETUP.md` | This document |

### Modified backend files:
| File | Changes |
|------|---------|
| `main.py` | Added `/api/rag/chat` with multi-turn history, `/api/rag/search` for semantic recall, `DELETE /entries/{entry_id}` with chunk sync, auto-indexing on entry creation, `/api/rag/retry-indexing` endpoint |
| `database.py` | Added `diary_chunks` collection binding |
| `models.py` | Added `DiaryChunkSchema`, `RAGChatMessage`, `RAGChatRequest`, `RAGChatResponse`, `RAGSourceRef`, `RAGSearchRequest`, `RAGSearchResponse`, `RAGSearchItem` |
| `requirements.txt` | Added `google-genai` |
| `.env` | Added RAG config variables |
| `.env.example` | Sanitized template |
| `test_rag.py` | Focused test suite covering chunking, prompt, embeddings, LLM, retrieval, indexing, isolation, multi-turn history, search, and deletion sync |

### Modified Flutter files:
| File | Changes |
|------|---------|
| `lib/services/mongodb_service.dart` | Added multi-turn `ragChat()`, `semanticSearch()`, and `deleteDiaryEntry()` |
| `lib/screens/ai_buddy_screen.dart` | Connected to RAG chat with conversation history context and interactive source citations linking to memories |
| `lib/screens/memory_recall_screen.dart` | Connected to Atlas Vector Search for semantic memory queries with graceful offline fallback |
| `lib/services/user_data_service.dart` | Added `entries` getter |

---

## Step 1: Get a Gemini API Key (FREE)

1. Go to https://aistudio.google.com/apikey
2. Click "Create API Key"
3. Copy the key (starts with `AIza...`)
4. Open `backend/.env` and paste it:
   ```
   GEMINI_API_KEY=AIzaSy...your-key-here
   ```

## Step 2: Install the Python dependency

```bash
cd backend
.\venv\Scripts\pip.exe install google-genai
```

Or reinstall everything:
```bash
.\venv\Scripts\pip.exe install -r requirements.txt
```

## Step 3: Create the MongoDB Atlas Vector Search Index

This is a **manual step** — it must be done in the MongoDB Atlas web UI.

1. Go to https://cloud.mongodb.com/ and select your Atlas project and cluster.
2. In **Data Explorer**, select database `MyEmotionalBuddy` and confirm the `diary_chunks` collection exists. Create that collection if it does not.
3. Open **Search & Vector Search** (the tab label can vary), select **Create Index**, and choose **JSON Editor** / **Vector Search**.
4. Set the index name to `diary_vector_index`, choose database `MyEmotionalBuddy` and collection `diary_chunks`, then paste this definition:
   ```json
   {
     "fields": [
       {
         "type": "vector",
         "path": "embedding",
         "numDimensions": 768,
         "similarity": "cosine"
       },
       {
         "type": "filter",
         "path": "user_id"
       },
       {
         "type": "filter",
         "path": "overall_emotion"
       }
     ]
   }
   ```
   Both `user_id` and `overall_emotion` must be Vector Search `filter` fields, not string fields. They support authenticated-user isolation and emotion-focused queries. If you already created the index without `overall_emotion`, edit its definition to add this field and wait until the updated index is Active.
5. Click **Create Search Index** and wait until its status is **Active**.

### If the index is missing

The backend detects the missing index and returns a 503 error with a clear message:
```
"Memory retrieval unavailable: Vector search index 'diary_vector_index' not found.
Please create it in MongoDB Atlas (see setup instructions)."
```

It does NOT silently fall back to unfiltered retrieval.

## Step 4: Index Existing Diary Entries (Backfill)

The backfill reads existing `diary_entries`, splits text into chunks, requests an embedding from the configured Gemini API, and writes chunk documents to `diary_chunks`. It does not modify the original diary documents. Diary text is sent to Google's Gemini embedding service, so only run this if that processing is acceptable for your data.

Ensure `backend/.env` has a valid `MONGO_URI`, `DB_NAME`, and `GEMINI_API_KEY`. From PowerShell, run:

```bash
cd backend
.\venv\Scripts\python.exe index_entries.py --diagnostics
```

Check the configuration and counts, then preview what remains to be indexed:

```bash
.\venv\Scripts\python.exe index_entries.py --dry-run
```

Run the backfill:

```bash
.\venv\Scripts\python.exe index_entries.py
```

Options:
- `--dry-run` — preview without making changes
- `--force` — re-index ALL entries (use when changing embedding model)
- `--user UID` — index only one user's entries
- `--retry` — retry failed embeddings only
- `--diagnostics` — show config + collection stats

The script skips entries already indexed and reports failed entries. After fixing a temporary embedding/API issue, retry chunks with:

```bash
.\venv\Scripts\python.exe index_entries.py --retry
```

The Atlas index must be **Active** before testing retrieval. If `diary_chunks` is empty after backfill, check the script's `Indexed`, `Skipped`, and `Failed` counts and verify that records in `diary_entries` have non-empty `textContent` and `userID`.

## Step 5: Restart the Backend

```bash
cd backend
.\venv\Scripts\python.exe -m uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

Check the terminal for:
```
[auth] Firebase Admin SDK initialized successfully.
```

## Step 6: Test in Flutter

1. Hot restart the Flutter app (press `R` capital R)
2. Navigate to the **AI Buddy** screen
3. Type a question like "Why have I been feeling stressed lately?"
4. The AI should respond with references to your past diary entries
5. Source date chips appear below the AI response

## Verification Checklist

- [ ] `GEMINI_API_KEY` set in `.env`
- [ ] `google-genai` installed in venv
- [ ] `diary_vector_index` created in MongoDB Atlas (status: Active)
- [ ] Existing entries indexed (`index_entries.py`)
- [ ] Backend running without errors
- [ ] New diary entries auto-index (check backend logs for "Auto-indexed new entry")
- [ ] AI Buddy screen returns real RAG responses with source chips
- [ ] One user cannot retrieve another user's memories (tested via `test_rag.py`)

Retrieval is limited to the configured `RAG_TOP_K` (5 by default) and is filtered to the signed-in user's `user_id`; it does not load every diary entry into the prompt.

## Running Tests

```bash
cd backend
.\venv\Scripts\pip.exe install pytest
.\venv\Scripts\python.exe -m pytest test_rag.py -v
```

Tests cover:
- Chunking (short text, empty text, long text, metadata preservation)
- Prompt construction (untrusted data handling, no-invention instruction)
- Embedding (success, empty text, batch, query task type)
- LLM generation (success, empty response, timeout)
- Retrieval (results, user filtering, embedding failure)
- Integration (full flow, no memories, missing config, empty message)
- User isolation (user A cannot retrieve user B's data)

## Configuration Reference

All settings in `backend/.env`:

| Variable | Default | Description |
|----------|---------|-------------|
| `GEMINI_API_KEY` | (empty) | **Required**. Free key from aistudio.google.com |
| `EMBEDDING_MODEL` | `gemini-embedding-001` | Gemini embedding model |
| `EMBEDDING_DIMENSIONS` | `768` | Vector dimensions |
| `LLM_MODEL` | `gemini-2.5-flash` | Gemini LLM model |
| `LLM_TIMEOUT_SECONDS` | `30` | LLM call timeout |
| `RAG_TOP_K` | `5` | Number of chunks to retrieve |
| `RAG_CHUNK_SIZE` | `500` | Max chars per chunk |
| `RAG_CHUNK_OVERLAP` | `50` | Overlap chars between chunks |
| `RAG_MAX_CONTEXT_CHARS` | `3000` | Max context sent to LLM |
| `VECTOR_INDEX_NAME` | `diary_vector_index` | Atlas vector search index name |
| `VECTOR_SEARCH_PATH` | `embedding` | Field with the embedding vector |
| `VECTOR_SEARCH_FILTER_PATH` | `user_id` | Field for user filtering |

## Safety Features

- **User isolation**: Retrieval is filtered by Firebase UID inside the `$vectorSearch` operation
- **Untrusted data**: Retrieved diary text is explicitly marked as data, not instructions
- **No invention**: System prompt instructs the LLM not to invent memories
- **Graceful failures**: Entry creation succeeds even if embedding fails; chunks saved for retry
- **No secrets in logs**: Firebase tokens, API keys, and diary content are never logged
- **Retry mechanism**: Failed embeddings can be retried via `/api/rag/retry-indexing` or `--retry` flag
