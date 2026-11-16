# RAG ATT&CK Investigator

A Python command-line project for asking questions about MITRE ATT&CK Enterprise. It identifies techniques from descriptions of observed behavior, retrieves supporting passages, and generates answers with numbered citations. It can also list the groups that the local corpus directly links to one or more techniques.

With the virtual environment active and the index built, run `./rag-attck-investigator` to choose local Ollama or a hosted API and enter a question. The terminal view shows progress and groups links by citation. Use `./rag-attck-investigator -help` to see all flags. `-h` and `--help` open the same help page.

## How it works

1. The data pipeline extracts technique cards and documented `uses` relationships from ATT&CK STIX. It writes those records to JSONL and splits long descriptions into searchable chunks.
2. BM25 matches terms in the chunk text. The answer scripts can expand Russian queries with a short English search phrase. Multilingual E5 scores chunks against the original query using precomputed embeddings. [E5 model card](https://huggingface.co/intfloat/multilingual-e5-small)
3. Reciprocal Rank Fusion (RRF) combines the BM25 and E5 rankings. A multilingual MiniLM cross-encoder reranks the leading candidates. Exact technique IDs take priority. The search returns up to five documents by default. [MiniLM model card](https://huggingface.co/cross-encoder/mmarco-mMiniLMv2-L12-H384-v1)
4. The context builder labels passages `[1]`, `[2]`, and so on and keeps the source links. The answer scripts send the question and context to the chosen model and check that every citation number refers to a supplied passage.

Supported requests to list groups by exact technique ID use a direct lookup over `documents.jsonl`. For a request covering several techniques, the lookup intersects group IDs and returns the records that support each match. This path runs locally without a model call.

## Installation on Linux

The commands below use Bash. You need Git, curl, and Python with `venv` and `pip`. The project has been tested with Python 3.14 on Linux. Internet access is required to download the corpus, dependencies, and model weights.

### 1. Clone the repository and install the Python dependencies

```bash
git clone https://github.com/theaecktann/rag_version_control.git
cd rag_version_control
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy rank-bm25 sentence-transformers rich
```

### 2. Download the ATT&CK corpus

Run these commands from the repository root. [ATT&CK Enterprise 20.0 STIX bundle](https://github.com/mitre-attack/attack-stix-data/blob/master/enterprise-attack/enterprise-attack-20.0.json)

```bash
mkdir -p data/raw
curl -fL -o data/raw/enterprise-attack-20.0.json \
  https://raw.githubusercontent.com/mitre-attack/attack-stix-data/master/enterprise-attack/enterprise-attack-20.0.json
```

Both extraction scripts use a fixed local path in the current checkout. In `data/techniques_injection.py` and `data/procedures_injection.py`, replace the `project_dir` assignment with the following line so each script can find the repository root.

```python
project_dir = Path(__file__).resolve().parents[1]
```

### 3. Download the embedding model and build the index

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

### 4. Verify the installation and launch the CLI

Check the help output and run a lookup that works before configuring an answer model.

```bash
./rag-attck-investigator -help
./rag-attck-investigator 'Which groups used T1490?'
```

To generate answers, either install and start Ollama and pull the model shown below, or get an API key and model ID from a Chat Completions provider. Then run `./rag-attck-investigator` and choose the backend in the menu. [Local model setup](#identify-a-technique-from-a-description) · [Hosted model setup](#use-a-hosted-model)

## Examples

### Identify a technique from a description

With Ollama running, pull the default Qwen model and ask a question in Russian. The expected technique is **Data Encrypted for Impact (`T1486`)**. [Ollama](https://ollama.com/)

```bash
ollama pull qwen3:4b-instruct-2507-q4_K_M
./rag-attck-investigator --backend local 'Как называется техника, при которой данные шифруют, чтобы сделать их недоступными?'
```

Use `--no-rewrite-query` to disable English query expansion. To inspect passages without generating an answer, run the context builder with a technique ID. `build_context.py` and `search_hybrid.py` also accept `--no-rerank` for comparison.

```bash
python build_context.py 'What is technique T1486?' --top-k 2
```

### Find groups linked to two techniques

```bash
./rag-attck-investigator 'Which groups used both T1490 and T1489?'
```

The Enterprise 20.0 corpus yields **Medusa Group**, **Sandworm Team**, and **Wizard Spider**, with source records for both technique links for each group.

### Use a hosted model

Choose `--backend api` in a terminal to enter the provider's model ID, base HTTPS URL, and API key before entering your question. The provider must support Chat Completions. The base URL typically ends in `/v1`. The command appends `/chat/completions`. The API key prompt hides your input.

```bash
./rag-attck-investigator --backend api
```

You can also supply the model with `--model`, the base URL with `--api-url` or `LLM_API_BASE_URL`, and the key with `API_KEY`. The URL flag takes precedence. Replace the example URL and model ID with the values from your provider.

```bash
export LLM_API_BASE_URL='https://provider.example/v1'
read -rsp 'API key: ' API_KEY
export API_KEY
printf '\n'
./rag-attck-investigator --backend api --model 'your-model-id' 'What is technique T1486?'
unset API_KEY LLM_API_BASE_URL
```

Retrieval runs locally. The provider receives the question during query expansion and receives the question and selected passages during answer generation. Keep API keys out of source files and Git history.

### Use the CLI in a script

With a question argument or piped input, the CLI defaults to Ollama. `--json` writes an object with `answer` and `sources` to stdout. `--plain` selects linear text output, `NO_COLOR=1` selects a monochrome terminal view, and `--no-input` disables interactive prompts. Exit codes are `0` for success, `1` for runtime errors, `2` for invalid input or configuration, `130` for Ctrl+C, and `141` for a closed output pipe.

```bash
printf '%s\n' 'Which groups used both T1490 and T1489?' | ./rag-attck-investigator --json
```

## Evaluation

```bash
python evaluate_retrieval.py
python -m unittest discover -s tests
```

The retrieval evaluation compares BM25 on whole documents, BM25 on chunks, E5, and hybrid RRF on the labelled cases in `tests/bm25_cases.jsonl`. It writes **Hit@1**, **Hit@5**, and **MRR@5** to `data/evaluation/retrieval_comparison.json`. The report measures retrieval before reranking and requires no LLM calls.
