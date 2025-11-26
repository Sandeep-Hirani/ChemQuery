# ChemiQuery – Chemical Management SQL Generation

This repository contains the artifacts for a SQL-generating language model tailored to a chemical inventory management system. The project bridges the gap between non-technical lab staff and the underlying SQL Server database by translating natural-language questions into schema-aware SQL with a fine-tuned T5 model and a LangChain-powered fallback workflow. It includes:

- Structured descriptions of every table relevant to the Chem_Chemical domain (`context.txt`).
- Prompt engineering notes and curated training pairs used to synthesize a high-quality instruction dataset (`Dataset_Prompt`, `sql_samples.json`).
- Two Jupyter notebooks: one focused on fine-tuning a T5 model for SQL generation and another that wires the model into a LangChain pipeline with a database fallback workflow.
- Project documentation in PDF form (`ReadMe.pdf`, `Report.pdf`).

The goal is to fine-tune a lightweight model that can translate natural-language questions about the chemical inventory into syntactically valid, schema-aware SQL queries that run against SQL Server.

## Project motivation

Maintaining an accurate view of chemical locations, hazards, and quantities is critical for compliance and safety. However, authoring SQL queries for tasks like “List reviewed chemicals with multiple health risk indicators” or “Find total quantity of chemicals stored in each room” is difficult for non-technical users. This project:

- Fine-tunes a T5 model so lab personnel can ask questions conversationally.
- Adds a LangChain pipeline with an instruction-tuned fallback LLM for robust query generation.
- Demonstrates how the approach fits into the larger chemical inventory management platform used by lab and safety stakeholders.

## Repository layout

- `context.txt` – canonical schema reference that seeds prompts and LangChain context loading.
- `Dataset_Prompt` – format guidelines and schema copy used while generating synthetic instruction data.
- `sql_samples.json` – 100+ QA pairs with ground-truth SQL, used directly for prompting or as seed data for augmentation.
- `FineTuneSQL.ipynb` – end-to-end notebook for loading datasets, tokenizing prompts, fine-tuning `t5-small`, and evaluating with ROUGE.
- `LangChainFallback.ipynb` – LangChain + LangGraph workflow that connects the fine-tuned model to a live SQL Server instance with automatic query retry.
- `ReadMe.pdf` / `Report.pdf` – supplemental context used during the course project.

## Getting started

### Prerequisites

- Python 3.10 or newer
- CUDA-capable GPU (recommended for fine-tuning)
- Access to a SQL Server instance that mirrors the schema shown in `context.txt`
- `pip`, `virtualenv` (or `conda`) for Python dependency management

### Environment setup

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
pip install --upgrade pip
pip install torch transformers datasets evaluate rouge_score scikit-learn pandas numpy langchain-community langchainhub langgraph langchain-openai python-dotenv pyodbc
```

> **Tip:** Keep Torch, Transformers, and LangChain versions in sync with your CUDA driver. Pin them in `requirements.txt` if you plan to share a replicable environment.

## Data and prompt resources

- **Schema context** (`context.txt`): referenced inside notebooks to keep the model grounded on the Chem_Chemical, Chem_Hazard, Chem_Substance, Chem_Item, Lard_RoomAuth, Room_Inventory, and Building tables.
- **Prompt template** (`Dataset_Prompt`): documents the expected JSON instruction format and includes an example question/answer triplet.
- **Synthetic QA pairs** (`sql_samples.json`): each entry has a `context`, `question`, and `answer`. Use it to augment open datasets (`b-mc2/sql-create-context`) before fine-tuning.
- **External datasets**: the notebooks additionally pull from Hugging Face datasets such as `b-mc2/sql-create-context`, `clinton/Text-tosql-v1`, and `know_sql` to diversify question styles.
- **Custom dataset**: 500 domain-specific samples that pair chemical-inventory prompts with gold SQL (e.g., “List all chemicals with quantities over 200 in Lab B”).

When expanding the dataset, follow the sample format so that new rows drop into the existing preprocessing code without changes.

## Fine-tuning workflow (`FineTuneSQL.ipynb`)

1. **Install libraries** directly in the notebook (`pip install evaluate datasets rouge_score`).
2. **Load base model** – defaults to `t5-small` with bfloat16 weights moved to CUDA if available.
3. **Load datasets** – pulls from the Hugging Face `b-mc2/sql-create-context` splits, the provided `sql_samples.json`, and optionally persisted datasets via `load_from_disk`.
4. **Preprocess** – concatenates table context and natural-language questions into a prompt of the form:
   ```
   Tables:
   <schema>

   Question:
   <question>

   Answer:
   ```
   Tokenization adds `input_ids` and `labels` required by Transformers.
5. **Train** – uses `Trainer` with `per_device_train_batch_size=16`, 2 epochs, and learning rate `5e-3`. Update these hyperparameters for larger models or datasets.
6. **Evaluate** – runs zero-shot inference before and after fine-tuning and reports ROUGE scores on a 25-sample subset.
7. **Persist artifacts** – fine-tuned checkpoints are saved under names such as `finetuned_model_2_epoch`. Point `dir_path` to reuse them without retraining.

### Hands-on fine-tuning checklist

Follow these concrete steps if you want to re-create the training run from scratch:

1. **Wire up experiment tracking** – Create a Weights & Biases account (`https://wandb.ai`), copy your API token, and run `wandb login` in the notebook when prompted so metrics stream to your dashboard.
2. **Set database credentials** – Create a `.env` file with
   ```
   server=<SQL Server host>
   database=<database name>
   username=<db username>
   password=<db password>
   ```
   These values are needed later when evaluating queries via LangChain.
3. **Run `FineTuneSQL.ipynb`** – Execute the cells sequentially. The notebook loads the datasets, tokenizes them, fine-tunes `t5-small`, and logs loss/ROUGE to W&B. Once the final cell completes, a checkpoint folder (for example `finetuned_model_2_epoch`) appears next to the notebook.
4. **Start a fallback LLM** – Launch a generic instruction-tuned model (e.g., `llama-3.2-3b-instruct`) locally or via an OpenAI-compatible endpoint. The LangChain workflow uses this whenever the primary model fails to generate runnable SQL.
5. **Run `LangChainFallback.ipynb`** – Ensure it can read the `.env`, then execute all cells. The graph first calls the fine-tuned T5 model, attempts to run the SQL against your database, and falls back to the generic LLM if execution errors. Edit the final cell’s question string to test different prompts.

## LangChain fallback pipeline (`LangChainFallback.ipynb`)

This notebook demonstrates how to deploy the fine-tuned model in front of a SQL Server database with automatic retries:

1. **Install LangChain stack** (`langchain-community`, `langgraph`, `langchain_openai`, etc.).
2. **Load credentials** via `.env` (expects `server`, `database`, `username`, `password`).
3. **Instantiate model endpoints** – loads the local fine-tuned T5 weights and also points a `ChatOpenAI` client at a local OpenAI-compatible server (e.g., LM Studio) for orchestrating prompts.
4. **Connect to SQL Server** with `SQLDatabase.from_uri(...)`, limiting tables to those relevant for chemical safety queries.
5. **Load schema context** from `context.txt` to supplement prompt generation.
6. **Define state + graph** – a `StateGraph` orchestrates steps: generate SQL via the LLM, execute against the database, run a fallback generator on error, and summarize the results into a natural-language answer.
7. **Run the agent** – stream the graph in the final cell to observe intermediate outputs for the sample query “List number of toxic chemicals that are also corrosive.”

Adjust the prompts in `query_prompt_template` or inject additional guardrails (e.g., regex-based validators) before running against production systems.

## Evaluation and validation

- **Qualitative** – compare the zero-shot and fine-tuned outputs on tricky joins (e.g., linking hazards with room inventory) to confirm schema awareness.
- **Quantitative** – the notebook computes ROUGE against human ground truth. Fine-tuning pushed ROUGE-1/2/L/Lsum from roughly 0.05 down to 0.996, and end-to-end tests produced correct SQL for ~95% of held-out chemical-inventory questions with an average response time near 5 seconds (generation + execution).
- **Runtime checks** – when using LangChain, watch for failed executions in the fallback node. Instrument retries or add tracing via LangSmith/Langfuse if available.

## Extending or reusing the project

- Swap in a larger base model (e.g., `t5-base`) once the dataset grows.
- Convert the notebooks into Python scripts for CI/CD deployment.
- Enhance `sql_samples.json` with more edge cases (aggregations, nested conditions) and regenerate training data.
- Add real-time validation or iterative query refinement to let users tweak prompts before running potentially expensive SQL.
- Optimize latency by profiling each LangChain step and, if needed, running both T5 and the fallback LLM behind lightweight APIs.
- Containerize the LangChain pipeline together with a SQL proxy so the demo can run reproducibly.

---
Feel free to open issues or discussions on your GitHub profile describing how the model was trained, the schema it targets, and how others can reproduce the fine-tuning steps using these assets.
