# MITRE ATT&CK RAG

A Python command-line project for asking questions about MITRE ATT&CK Enterprise. It identifies techniques from descriptions of observed behavior, retrieves supporting passages, and generates answers with numbered citations. It can also list the groups that the local corpus directly links to one or more techniques.

## How it works

1. The data pipeline extracts technique cards and documented `uses` relationships from ATT&CK STIX. It writes those records to JSONL and splits long descriptions into searchable chunks.
2. BM25 matches terms in the chunk text. The answer scripts can expand Russian queries with a short English search phrase. Multilingual E5 scores chunks against the original query using precomputed embeddings. [E5 model card](https://huggingface.co/intfloat/multilingual-e5-small)
3. Reciprocal Rank Fusion (RRF) combines the BM25 and E5 rankings. A multilingual MiniLM cross-encoder reranks the leading candidates. Exact technique IDs take priority. The search returns up to five documents by default. [MiniLM model card](https://huggingface.co/cross-encoder/mmarco-mMiniLMv2-L12-H384-v1)
4. The context builder labels passages `[1]`, `[2]`, and so on and keeps the source links. The answer scripts send the question and context to the chosen model and check that every citation number refers to a supplied passage.

Supported requests to list groups by exact technique ID use a direct lookup over `documents.jsonl`. For a request covering several techniques, the lookup intersects group IDs and returns the records that support each match. This path runs locally without a model call.

## Setup

The commands below use Bash. The project has been tested with Python 3.14 on Linux.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy rank-bm25 sentence-transformers
```

### Build the corpus and index

Download the ATT&CK Enterprise 20.0 STIX bundle and save it as `data/raw/enterprise-attack-20.0.json`. [STIX bundle](https://github.com/mitre-attack/attack-stix-data/blob/master/enterprise-attack/enterprise-attack-20.0.json)

Both extraction scripts currently use a fixed path. Set `project_dir` in `data/techniques_injection.py` and `data/procedures_injection.py` to your repository root.

Run once with network access to cache the tokenizer and the model used by the offline indexing scripts.

```bash
python - <<'PY'
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer

from build_embeddings import MODEL_CACHE, MODEL_NAME, MODEL_REVISION

AutoTokenizer.from_pretrained(MODEL_NAME)
SentenceTransformer(MODEL_NAME, revision=MODEL_REVISION, cache_folder=str(MODEL_CACHE), device="cpu")
PY
```

```bash
python data/techniques_injection.py
python data/procedures_injection.py
python data/prepare_documents.py
python build_chunks.py
python build_embeddings.py
```

The generated corpus lives in `data/processed/`. The NumPy embedding matrix, chunk IDs, and index manifest live in `data/embeddings/`. MiniLM downloads its weights to `data/model_cache/` the first time it runs.

## Examples

### Identify a technique from a description

With Ollama running, pull the default Qwen model and ask a question in Russian. The expected technique is **Data Encrypted for Impact (`T1486`)**. [Ollama](https://ollama.com/)

```bash
ollama pull qwen3:4b-instruct-2507-q4_K_M
python answer_question.py 'Как называется техника, при которой данные шифруют, чтобы сделать их недоступными?'
```

Use `--no-rewrite-query` to disable English query expansion. To inspect passages without generating an answer, run the context builder with a technique ID. `build_context.py` and `search_hybrid.py` also accept `--no-rerank` for comparison.

```bash
python build_context.py 'What is technique T1486?' --top-k 2
```

### Find groups linked to two techniques

```bash
python answer_question.py 'Which groups used both T1490 and T1489?'
```

The Enterprise 20.0 corpus yields **Medusa Group**, **Sandworm Team**, and **Wizard Spider**, with source records for both technique links for each group.

### Use a hosted model

`answer_question_api.py` uses OpenAI Responses with `gpt-5-mini` by default and reads `OPENAI_API_KEY`. For a provider with an OpenAI-compatible Chat Completions endpoint, set `LLM_API_BASE_URL` and `LLM_API_KEY` and pass the provider's model ID with `--model`. Retrieval runs locally. The selected provider receives the question for query expansion and the question with the selected passages for answer generation.

```bash
read -rsp 'OpenAI API key: ' OPENAI_API_KEY
export OPENAI_API_KEY
printf '\n'
python answer_question_api.py 'What is technique T1486?'
unset OPENAI_API_KEY
```

Enter API keys through the terminal or a secret manager and keep them out of source files and Git history.

## Evaluation

```bash
python evaluate_retrieval.py
python -m unittest discover -s tests
```

The retrieval evaluation compares BM25 on whole documents, BM25 on chunks, E5, and hybrid RRF on the labelled cases in `tests/bm25_cases.jsonl`. It writes **Hit@1**, **Hit@5**, and **MRR@5** to `data/evaluation/retrieval_comparison.json`. The report measures retrieval before reranking and requires no LLM calls.

The manual test set covers technique identification, platform metadata, and group relationships. [Questions and expected answers](tests/test_questions.txt)
