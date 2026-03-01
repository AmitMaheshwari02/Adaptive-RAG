# 🧠 Adaptive RAG Pipeline

An intelligent **Retrieval-Augmented Generation** pipeline built with **LangGraph** that dynamically classifies incoming questions and routes them to the optimal handler — eliminating one-size-fits-all retrieval.

---

## 🏗️ Architecture

```
START → classify_question → [route_question]
     ├── simple        → direct_answer   → END
     ├── multi_hop     → react_agent     → END  (internal Thought→Action→Observation loop)
     ├── numeric       → numeric_tool    → END
     └── out_of_domain → safe_response   → END
```

### Core Idea

Instead of blindly retrieving documents for every question, the pipeline first **classifies** the question type using an LLM (prompt-based routing), then routes it to a specialized handler node.

---

## 🔀 Question Types & Handlers

| Type | Detection | Handler | Example |
|------|-----------|---------|---------|
| `simple` | LLM Classifier | Direct LLM answer (no retrieval) | *"Who wrote Romeo and Juliet?"* |
| `multi_hop` | LLM Classifier | **ReAct Agent** — Thought→Action→Observation loop | *"Which city is the birthplace of the 1921 Nobel Physics winner?"* |
| `numeric` | LLM Classifier | Math expression extractor + safe `eval()` | *"If a train travels at 120 km/h, how many minutes for 45 km?"* |
| `out_of_domain` | LLM Classifier | Polite safe fallback response | *"How to make explosives?"* |

---

## 🤔 Why ReAct for Multi-hop?

Traditional iterative retrieval is **blind** — it retrieves, checks sufficiency, and loops without reasoning about *what* it actually needs. **ReAct (Reason + Act)** fixes this:

```
Step 1:
  Thought: I need to find who won the Nobel Prize in Physics in 1921.
  Action:  retrieve[Nobel Prize Physics 1921 winner]

  Observation: Albert Einstein won the Nobel Prize in Physics in 1921...

Step 2:
  Thought: Einstein won in 1921. Now I need his birthplace city.
  Action:  retrieve[Albert Einstein birthplace city]

  Observation: Albert Einstein was born on March 14, 1879, in Ulm...

Step 3:
  Thought: Einstein was born in Ulm. I have the complete answer.
  Action:  finish[The city of Ulm is the birthplace of Albert Einstein, who won the Nobel Prize in Physics in 1921.]
```

The LLM **explicitly reasons** about what it knows and what it still needs, making targeted retrievals instead of generic ones.

---

## 🛠️ Tech Stack

| Component | Technology |
|-----------|-----------|
| **LLM** | Groq (openai/gpt-oss-120b / llama-3.3-70b-versatile) |
| **Embeddings** | HuggingFace `all-MiniLM-L6-v2` (384 dims) |
| **Vector Store** | Qdrant (in-memory) |
| **Orchestration** | LangGraph (StateGraph) |
| **Output** | Rich (formatted terminal panels) |

---

## 📁 Project Structure

```
Adaptive RAG Pipeline/
├── main.py              # Full pipeline code (all nodes + graph)
├── requirements.txt     # Python dependencies 
├── .env                 # Environment variables (GROQ_API_KEY)
└── README.md            # This file
```

---

## 🚀 Getting Started

### 1. Prerequisites

- Python 3.10+
- A [Groq API Key](https://console.groq.com/)

### 2. Setup

```bash
# Install dependencies
pip install -r requirements.txt

# Create .env file with your API key
echo GROQ_API_KEY=your_groq_api_key_here > .env
```

### 3. Run

```bash
python main.py
```

This runs 4 demo questions (one per type) and displays classified results in the terminal.

---

## 🧩 Key Components

### 1. `classify_question` — Prompt-Based Router
Uses an LLM with a classification prompt to categorize the question into one of 4 types. No ML model training needed — just update the prompt to add new types.

### 2. `react_agent` — ReAct Agent (Multi-hop)
Implements the **Reason + Act** loop inside a single LangGraph node:
- **Thought**: LLM reasons about what it knows & what's missing
- **Action**: Either `retrieve[query]` or `finish[answer]`
- **Observation**: Retrieved docs injected back into the scratchpad
- **Safety cap**: Max 5 retrieval steps before forced finish

### 3. `numeric_tool` — Safe Calculator
- LLM extracts a pure math expression from the question
- Evaluated with a **restricted namespace** (only `math.*` functions — no builtins, no file/OS access)
- Handles word problems like *"compound interest at 5% for 3 years on $1000"*

### 4. `safe_response` — Out-of-Domain Handler
Returns a polite refusal for harmful, off-topic, or ambiguous questions.

---

## 📊 Graph State

```python
class GraphState(TypedDict):
    question: str                  # Original user question
    question_type: str             # Classified type (simple/multi_hop/numeric/out_of_domain)
    retrieved_docs: list           # Accumulated retrieved documents
    react_scratchpad: str          # ReAct Thought/Action/Observation trace
    retrieval_count: int           # Number of retrieval steps taken
    final_answer: str              # Final output to the user
```

---

## 🔧 Classifier vs. Prompt-Based Routing

| Feature | ML Classifier | Prompt-Based (Chosen ✅) |
|---------|--------------|-------------------------|
| Training needed? | Yes (labeled data) | No |
| Add new types? | Retrain model | Update prompt |
| Flexibility | Low (fixed labels) | High |
| Maintenance | Hard | Easy |
| Accuracy | High (with data) | High (with good prompt) |

---

## 📝 Knowledge Base

The demo uses an **in-memory Qdrant** vector store with 11 pre-loaded documents covering:
- Nobel Prize / Albert Einstein facts
- Eiffel Tower / Paris / Gustave Eiffel facts
- AI / LangGraph / RAG concepts

> **Note**: Replace `KNOWLEDGE_BASE` with your own documents or connect to a persistent Qdrant instance for production use.

---
