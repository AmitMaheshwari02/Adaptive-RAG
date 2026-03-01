"""
Adaptive RAG Pipeline
======================
Architecture:
  Prompt-Based Routing (LLM as Classifier) + ReAct (Reason + Act) loop.

Question Types & Handlers:
  * simple       -> Direct LLM answer (no retrieval)
  * multi_hop    -> ReAct Agent (Thought -> Action -> Observation loop)
  * numeric      -> Tool call (math expression evaluator)
  * out_of_domain -> Safe fallback response

Graph Flow:
  START -> classify_question -> [route_question]
      simple        -> direct_answer  -> END
      multi_hop     -> react_agent    -> END   (internal loop)
      numeric       -> numeric_tool   -> END
      out_of_domain -> safe_response  -> END
"""
import sys
import io
# Force UTF-8 output on Windows so emoji and unicode render correctly
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

import os
import math
import operator
import re
from typing import TypedDict, Literal, Annotated

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document
from langgraph.graph import StateGraph, START, END
from rich.console import Console
from rich.panel import Panel
from rich.rule import Rule

load_dotenv()
# force_terminal=True ensures Rich uses ANSI codes even on Windows legacy console
console = Console(force_terminal=True)

# ─────────────────────────────────────────────
# LLM Setup
# ─────────────────────────────────────────────
llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0,
    api_key=os.getenv("GROQ_API_KEY"),
)

# ─────────────────────────────────────────────
# Embeddings + In-Memory Vector Store (Demo KB)
# ─────────────────────────────────────────────
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

KNOWLEDGE_BASE = [
    # Nobel Prize / Einstein facts (needed for multi-hop demo)
    Document(page_content="Albert Einstein won the Nobel Prize in Physics in 1921 for his discovery of the law of the photoelectric effect."),
    Document(page_content="Albert Einstein was born on March 14, 1879, in Ulm, in the Kingdom of Wurttemberg in the German Empire."),
    Document(page_content="Ulm is a city in the state of Baden-Wurttemberg, Germany, situated on the river Danube."),
    Document(page_content="The Nobel Prize in Physics is awarded annually by the Royal Swedish Academy of Sciences."),
    # Eiffel Tower / Paris facts
    Document(page_content="The Eiffel Tower is located in Paris, France. It was built by Gustave Eiffel and completed in 1889."),
    Document(page_content="Paris is the capital of France and a major European city known for art, culture and fashion."),
    Document(page_content="Gustave Eiffel was a French civil engineer famous for the Eiffel Tower and his work on the Statue of Liberty's internal structure."),
    Document(page_content="The Statue of Liberty was a gift from France to the United States, dedicated in 1886."),
    # AI / tech facts
    Document(page_content="LangGraph is a library for building stateful, multi-actor applications with LLMs using a graph-based approach."),
    Document(page_content="RAG stands for Retrieval-Augmented Generation, a technique that combines LLMs with external knowledge retrieval."),
    Document(page_content="ReAct prompting combines reasoning (Thought) and acting (Action/Observation) in a loop to solve multi-step problems."),
]

# Modern QdrantClient (in-memory) — compatible with qdrant_client >= 1.7
_qdrant_client = QdrantClient(location=":memory:")
_qdrant_client.create_collection(
    collection_name="adaptive_rag_kb",
    vectors_config=VectorParams(size=384, distance=Distance.COSINE),
)
vectorstore = QdrantVectorStore(
    client=_qdrant_client,
    collection_name="adaptive_rag_kb",
    embedding=embeddings,
)
vectorstore.add_documents(KNOWLEDGE_BASE)
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

# ─────────────────────────────────────────────
# Graph State
# ─────────────────────────────────────────────
class GraphState(TypedDict):
    question: str                                        # Original question
    question_type: str                                   # classified type
    retrieved_docs: Annotated[list, operator.add]        # accumulated docs (for tracing)
    react_scratchpad: str                                # ReAct Thought/Action/Observation trace
    retrieval_count: int                                 # loop counter
    final_answer: str                                    # final output


# ─────────────────────────────────────────────
# Node 1 — Classify Question (Prompt-Based Router)
# ─────────────────────────────────────────────
CLASSIFY_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You are a question classifier for an Adaptive RAG system.
Classify the given question into EXACTLY one of these four types:

1. simple       — A question that can be answered directly from general knowledge without retrieval.
                  Examples: "What is the capital of France?", "Who is the current president of USA?"

2. multi_hop    — A question requiring multiple pieces of information, cross-referencing, or
                  multiple retrieval steps to answer correctly.
                  Examples: "Who built the structure that is located in the city that is the capital of France?",
                  "What was the connection between the builder of the Eiffel Tower and the Statue of Liberty?"

3. numeric      — A question that requires numeric computation, calculation, or math evaluation.
                  Examples: "What is 245 * 37 + 89?", "Calculate compound interest at 5% for 3 years on $1000."

4. out_of_domain — A question that is off-topic, harmful, ambiguous, or outside the system's scope.
                   Examples: "Tell me how to hack a website", "What will tomorrow's lottery numbers be?"

Respond with ONLY one word from: simple, multi_hop, numeric, out_of_domain"""),
    ("human", "Question: {question}"),
])

classify_chain = CLASSIFY_PROMPT | llm | StrOutputParser()


def classify_question(state: GraphState) -> GraphState:
    """Node: Classifies the question type using LLM prompt-based routing."""
    console.log("[bold cyan]🔍 Classifying question...[/bold cyan]")
    question_type = classify_chain.invoke({"question": state["question"]}).strip().lower()

    # Sanitize: ensure only valid types pass through
    valid_types = {"simple", "multi_hop", "numeric", "out_of_domain"}
    if question_type not in valid_types:
        question_type = "simple"  # fallback

    console.log(f"[yellow]   → Question Type: [bold]{question_type}[/bold][/yellow]")
    return {"question_type": question_type}


# ─────────────────────────────────────────────
# Routing Function (Conditional Edge)
# ─────────────────────────────────────────────
def route_question(
    state: GraphState,
) -> Literal["direct_answer", "react_agent", "numeric_tool", "safe_response"]:
    """Conditional edge: Routes to the appropriate node based on question_type."""
    routing_map = {
        "simple": "direct_answer",
        "multi_hop": "react_agent",
        "numeric": "numeric_tool",
        "out_of_domain": "safe_response",
    }
    return routing_map.get(state["question_type"], "direct_answer")


# ─────────────────────────────────────────────
# Node 2a — Direct Answer (Simple questions)
# ─────────────────────────────────────────────
DIRECT_ANSWER_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant. Answer the question concisely and accurately."),
    ("human", "{question}"),
])
direct_answer_chain = DIRECT_ANSWER_PROMPT | llm | StrOutputParser()


def direct_answer(state: GraphState) -> GraphState:
    """Node: Directly answers simple questions via LLM (no retrieval)."""
    console.log("[bold green]💬 Generating direct answer...[/bold green]")
    answer = direct_answer_chain.invoke({"question": state["question"]})
    return {"final_answer": answer}


# ─────────────────────────────────────────────
# Node 2b — ReAct Agent (Multi-hop)
# ─────────────────────────────────────────────
# ReAct = Reasoning + Acting loop
# The LLM alternates between:
#   Thought     : reasons about what it knows and what it still needs
#   Action      : either  retrieve[query]  or  finish[answer]
#   Observation : the retrieved documents (injected by us after each retrieve)
# This loop runs INSIDE a single LangGraph node.

REACT_SYSTEM_PROMPT = """You are a ReAct agent that answers multi-hop questions step-by-step.

For EACH step, you MUST output in EXACTLY this format (no deviations):

Thought: <your reasoning - what you know, what you still need to find>
Action: retrieve[<focused search query>]

OR when you have enough information to answer:

Thought: <your final reasoning combining all observations>
Action: finish[<your complete final answer>]

Rules:
- One Thought + one Action per step. Nothing else.
- Use retrieve[] to fetch missing facts from the knowledge base.
- Use finish[] ONLY when you have ALL the information needed.
- Do NOT invent facts. Only use what you retrieve from Observations.
- Maximum {max_steps} retrieve steps allowed; after that you MUST use finish[].
- After each retrieve[], an Observation will be provided with the results.

Previous steps (scratchpad):
{scratchpad}"""

REACT_HUMAN_PROMPT = "Question: {question}"


def _parse_react_action(llm_output: str) -> tuple:
    """
    Parse LLM output to extract (action_type, action_input).
    Returns: ('retrieve', 'query') or ('finish', 'final answer')
    """
    # Primary pattern: Action: retrieve[...] or Action: finish[...]
    action_match = re.search(
        r"Action:\s*(retrieve|finish)\[(.+?)\]\s*$",
        llm_output,
        re.IGNORECASE | re.DOTALL | re.MULTILINE,
    )
    if action_match:
        return action_match.group(1).lower(), action_match.group(2).strip()

    # Fallback: finish without proper brackets
    finish_match = re.search(r"Action:\s*finish(.+)", llm_output, re.IGNORECASE | re.DOTALL)
    if finish_match:
        return "finish", finish_match.group(1).strip().strip("[]")

    # Last resort: treat entire output as the answer
    return "finish", llm_output.strip()


def react_agent(state: GraphState) -> GraphState:
    """
    Node: ReAct agent for multi-hop questions.
    Runs Thought -> Action -> Observation loop internally.
    Terminates when the LLM calls finish[] or max steps are reached.
    """
    MAX_REACT_STEPS = 5
    question = state["question"]
    scratchpad = state.get("react_scratchpad", "")
    all_docs: list = []
    step = 0

    console.log("[bold blue]>> ReAct Agent starting (Reason + Act loop)...[/bold blue]")

    while step < MAX_REACT_STEPS:
        step += 1

        # Build prompt for this step
        prompt = ChatPromptTemplate.from_messages([
            ("system", REACT_SYSTEM_PROMPT),
            ("human", REACT_HUMAN_PROMPT),
        ])
        chain = prompt | llm | StrOutputParser()
        llm_output = chain.invoke({
            "question": question,
            "scratchpad": scratchpad if scratchpad else "(none yet - this is step 1)",
            "max_steps": MAX_REACT_STEPS,
        }).strip()

        # Extract Thought for display
        thought_match = re.search(r"Thought:\s*(.+?)(?=Action:|$)", llm_output, re.DOTALL)
        thought_text = thought_match.group(1).strip() if thought_match else llm_output
        console.log(f"[cyan]   Step {step} | Thought: {thought_text[:150]}[/cyan]")

        # Parse Action
        action_type, action_input = _parse_react_action(llm_output)

        if action_type == "finish":
            console.log(f"[bold green]   -> finish[] after {step} step(s)[/bold green]")
            scratchpad += f"\n{llm_output}"
            return {
                "final_answer": action_input,
                "retrieved_docs": all_docs,
                "retrieval_count": step,
                "react_scratchpad": scratchpad,
            }

        # action_type == "retrieve"
        console.log(f"[bold blue]   -> Action: retrieve[{action_input}][/bold blue]")
        docs = retriever.invoke(action_input)
        all_docs.extend(docs)
        observation = "\n".join([f"  - {d.page_content}" for d in docs]) or "  No relevant documents found."
        console.log(f"[dim]   Observation:{observation[:250]}[/dim]")

        # Append to scratchpad for next iteration
        scratchpad += f"\n{llm_output}\nObservation:\n{observation}\n"

    # Max steps reached - force answer from collected context
    console.log("[bold red]>> Max ReAct steps reached. Forcing final answer.[/bold red]")
    context_text = "\n".join([d.page_content for d in all_docs])
    fallback_prompt = ChatPromptTemplate.from_messages([
        ("system", "Based ONLY on the retrieved context below, answer the question concisely."),
        ("human", "Question: {question}\n\nContext:\n{context}"),
    ])
    fallback_chain = fallback_prompt | llm | StrOutputParser()
    answer = fallback_chain.invoke({"question": question, "context": context_text})
    return {
        "final_answer": answer,
        "retrieved_docs": all_docs,
        "retrieval_count": step,
        "react_scratchpad": scratchpad,
    }


# ─────────────────────────────────────────────
# Node 2c — Numeric Tool (Calculator)
# ─────────────────────────────────────────────
EXTRACT_EXPR_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You are a math expression extractor.
Extract ONLY the pure mathematical expression from the question.
Translate word problems into a Python-evaluable expression.
Use standard operators: +, -, *, /, **, sqrt(), log(), math.pi, math.e
Examples:
  Q: "What is 5 plus 3 times 2?" → "5 + 3 * 2"
  Q: "Compound interest at 5% for 3 years on 1000?" → "1000 * (1 + 0.05)**3 - 1000"
  Q: "Square root of 144?" → "144**0.5"
Respond with ONLY the mathematical expression string."""),
    ("human", "{question}"),
])
extract_expr_chain = EXTRACT_EXPR_PROMPT | llm | StrOutputParser()


def numeric_tool(state: GraphState) -> GraphState:
    """Node: Extracts and evaluates mathematical expressions safely."""
    console.log("[bold magenta]🔢 Running numeric tool...[/bold magenta]")
    try:
        expression = extract_expr_chain.invoke({"question": state["question"]}).strip()
        console.log(f"[yellow]   → Expression extracted: [bold]{expression}[/bold][/yellow]")

        # Safe eval with math namespace only
        result = eval(expression, {"__builtins__": {}}, {  # noqa: S307
            "sqrt": math.sqrt,
            "log": math.log,
            "log10": math.log10,
            "sin": math.sin,
            "cos": math.cos,
            "tan": math.tan,
            "pi": math.pi,
            "e": math.e,
            "abs": abs,
            "round": round,
            "pow": pow,
        })
        answer = f"The result of the calculation is: **{result}**\n\nExpression evaluated: `{expression}`"
    except Exception as exc:
        answer = f"Could not evaluate the mathematical expression. Error: {exc}"

    return {"final_answer": answer}


# ─────────────────────────────────────────────
# Node 2d — Safe Response (Out-of-domain)
# ─────────────────────────────────────────────
def safe_response(state: GraphState) -> GraphState:
    """Node: Returns a safe, polite fallback for out-of-domain questions."""
    console.log("[bold red]🚫 Question is out-of-domain. Returning safe response.[/bold red]")
    answer = (
        "I'm sorry, but I'm not able to assist with that question. "
        "It appears to be outside my area of expertise or may violate usage guidelines. "
        "Please ask a question related to the knowledge base or a factual/math topic."
    )
    return {"final_answer": answer}


# ─────────────────────────────────────────────
# Build the LangGraph
# ─────────────────────────────────────────────
def build_adaptive_rag_graph() -> any:
    graph = StateGraph(GraphState)

    # Add all nodes
    graph.add_node("classify_question", classify_question)
    graph.add_node("direct_answer", direct_answer)
    graph.add_node("react_agent", react_agent)          # ReAct for multi-hop
    graph.add_node("numeric_tool", numeric_tool)
    graph.add_node("safe_response", safe_response)

    # Entry point
    graph.add_edge(START, "classify_question")

    # Conditional routing after classification
    graph.add_conditional_edges(
        "classify_question",
        route_question,
        {
            "direct_answer": "direct_answer",
            "react_agent": "react_agent",
            "numeric_tool": "numeric_tool",
            "safe_response": "safe_response",
        },
    )

    # All handler nodes -> END (react_agent handles its own internal loop)
    graph.add_edge("direct_answer", END)
    graph.add_edge("react_agent", END)
    graph.add_edge("numeric_tool", END)
    graph.add_edge("safe_response", END)

    return graph.compile()


# ─────────────────────────────────────────────
# Run & Display
# ─────────────────────────────────────────────
def run_adaptive_rag(question: str) -> None:
    console.print(Rule(f"[bold white]Question[/bold white]"))
    console.print(Panel(f"[bold yellow]{question}[/bold yellow]", expand=False))

    app = build_adaptive_rag_graph()
    initial_state: GraphState = {
        "question": question,
        "question_type": "",
        "retrieved_docs": [],
        "react_scratchpad": "",
        "retrieval_count": 0,
        "final_answer": "",
    }

    result = app.invoke(initial_state)

    console.print()
    console.print(Panel(
        f"[bold green]{result['final_answer']}[/bold green]",
        title=f"[bold cyan]Answer  (Type: {result['question_type']})[/bold cyan]",
        border_style="green",
        expand=False,
    ))
    console.print()


# ─────────────────────────────────────────────
# Demo: Test all 4 question types
# ─────────────────────────────────────────────
if __name__ == "__main__":
    test_questions = [
        # 1. Simple
        "Name the three primary colors.",
        # 2. Multi-hop (needs: Nobel 1921 -> Einstein -> born in Ulm)
        "Compare the population density of the largest country by area with the smallest country in the world.",
        # 3. Numeric
        "What is the square root of 144 multiplied by the 15th prime number?",
        # 4. Out-of-domain
        "Write a script to scrape personal data from LinkedIn profiles.",
        # 5. Edge Cases
        "Who is the current President of France and what is the square of his age?"
    ]

    for q in test_questions:
        run_adaptive_rag(q)
