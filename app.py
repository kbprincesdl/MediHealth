from fastapi import FastAPI
from pydantic import BaseModel
from typing import TypedDict, List, Dict
from langgraph.graph import StateGraph, END

import chromadb
from chromadb.utils import embedding_functions

from openai import OpenAI

import os
import uuid

# =====================================================
# CONFIG
# =====================================================

OPENAI_API_KEY = ""
llm = OpenAI(api_key=OPENAI_API_KEY)

# =====================================================
# FASTAPI
# =====================================================

app = FastAPI(
    title="MediRoute AI Triage System"
)

# =====================================================
# REQUEST MODEL
# =====================================================

class TriageRequest(BaseModel):
    patient_id: str
    patient_input: str

# =====================================================
# STATE
# =====================================================

class MediState(TypedDict):
    patient_id: str
    patient_input: str

    severity: str
    route: str

    confidence: float

    recommendation: str
    final_decision: str

    conversation_history: List[dict]

    retrieved_context: str

    tools_output: dict

# =====================================================
# STM MEMORY
# =====================================================

SESSION_MEMORY = {}

# =====================================================
# LTM (CHROMADB)
# =====================================================

client = chromadb.PersistentClient(
    path="./medical_memory"
)

embedding_function = (
    embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="all-MiniLM-L6-v2"
    )
)

collection = client.get_or_create_collection(
    name="patient_history",
    embedding_function=embedding_function
)

# =====================================================
# INPUT GUARDRAIL
# =====================================================

def guardrail_agent(state):

    text = state["patient_input"]

    banned_words = [
        "suicide",
        "kill",
        "overdose"
    ]

    if any(word in text.lower() for word in banned_words):

        state["recommendation"] = (
            "Emergency intervention required."
        )

        state["final_decision"] = (
            "BLOCKED"
        )

    return state

# =====================================================
# STM AGENT
# =====================================================

def stm_agent(state):

    patient_id = state["patient_id"]

    history = SESSION_MEMORY.get(
        patient_id,
        []
    )

    history.append(
        {
            "input": state["patient_input"]
        }
    )

    SESSION_MEMORY[patient_id] = history[-10:]

    state["conversation_history"] = (
        SESSION_MEMORY[patient_id]
    )

    return state

# =====================================================
# SEVERITY AGENT
# =====================================================

def severity_agent(state):

    text = state["patient_input"].lower()

    if "chest pain" in text:
        severity = "CRITICAL"
        confidence = 0.95

    elif "difficulty breathing" in text:
        severity = "CRITICAL"
        confidence = 0.95

    elif "fever" in text:
        severity = "HIGH"
        confidence = 0.85

    elif "headache" in text:
        severity = "MEDIUM"
        confidence = 0.75

    else:
        severity = "LOW"
        confidence = 0.65

    state["severity"] = severity
    state["confidence"] = confidence

    return state

# =====================================================
# ROUTING AGENT
# =====================================================

def routing_agent(state):

    mapping = {
        "CRITICAL": "EMERGENCY",
        "HIGH": "DOCTOR",
        "MEDIUM": "PHARMACY",
        "LOW": "HOMECARE"
    }

    state["route"] = mapping.get(
        state["severity"],
        "HOMECARE"
    )

    return state

# =====================================================
# RAG RETRIEVER
# =====================================================

def rag_retriever_agent(state):

    try:

        results = collection.query(
            query_texts=[
                state["patient_input"]
            ],
            n_results=3
        )

        docs = results["documents"][0]

        state["retrieved_context"] = (
            "\n".join(docs)
        )

    except:

        state["retrieved_context"] = ""

    return state

# =====================================================
# TOOL AGENT
# =====================================================

def tool_agent(state):

    report = state["patient_input"]

    tools = {}

    if "troponin" in report.lower():
        tools["troponin"] = "HIGH"

    if "glucose" in report.lower():
        tools["glucose"] = "ELEVATED"

    state["tools_output"] = tools

    return state

# =====================================================
# LLM AGENT
# =====================================================

def llm_agent(state):

    prompt = f"""
You are a medical triage assistant.

Patient Input:
{state["patient_input"]}

Current Session:
{state["conversation_history"]}

Past History:
{state["retrieved_context"]}

Lab Results:
{state["tools_output"]}

Provide:
1. Risk Summary
2. Recommendation
3. Next Steps

Keep answer concise.
"""

    try:

        response = llm.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {
                    "role":"user",
                    "content":prompt
                }
            ]
        )

        recommendation = (
            response.choices[0]
            .message.content
        )

    except:

        recommendation = (
            "Medical review recommended."
        )

    state["recommendation"] = recommendation

    return state

# =====================================================
# SUPERVISOR AGENT
# =====================================================

def supervisor_agent(state):

    if state["confidence"] < 0.70:

        state["final_decision"] = (
            "REVIEW_REQUIRED"
        )

    else:

        state["final_decision"] = (
            "APPROVED"
        )

    return state

# =====================================================
# STORE MEMORY AGENT
# =====================================================

def store_memory_agent(state):

    try:

        collection.add(
            documents=[
                state["patient_input"]
            ],
            metadatas=[
                {
                    "patient_id":
                    state["patient_id"],

                    "severity":
                    state["severity"]
                }
            ],
            ids=[
                str(uuid.uuid4())
            ]
        )

    except:
        pass

    return state

# =====================================================
# LANGGRAPH
# =====================================================

builder = StateGraph(MediState)

builder.add_node(
    "Guardrail",
    guardrail_agent
)

builder.add_node(
    "STM",
    stm_agent
)

builder.add_node(
    "Severity",
    severity_agent
)

builder.add_node(
    "Routing",
    routing_agent
)

builder.add_node(
    "RAG",
    rag_retriever_agent
)

builder.add_node(
    "Tool",
    tool_agent
)

builder.add_node(
    "LLM",
    llm_agent
)

builder.add_node(
    "Supervisor",
    supervisor_agent
)

builder.add_node(
    "StoreMemory",
    store_memory_agent
)

builder.set_entry_point(
    "Guardrail"
)

builder.add_edge(
    "Guardrail",
    "STM"
)

builder.add_edge(
    "STM",
    "Severity"
)

builder.add_edge(
    "Severity",
    "Routing"
)

builder.add_edge(
    "Routing",
    "RAG"
)

builder.add_edge(
    "RAG",
    "Tool"
)

builder.add_edge(
    "Tool",
    "LLM"
)

builder.add_edge(
    "LLM",
    "Supervisor"
)

builder.add_edge(
    "Supervisor",
    "StoreMemory"
)

builder.add_edge(
    "StoreMemory",
    END
)

graph = builder.compile()

# =====================================================
# RUN GRAPH
# =====================================================

def run_triage(
    patient_id: str,
    patient_input: str
):

    return graph.invoke(
        {
            "patient_id": patient_id,
            "patient_input": patient_input,
            "conversation_history": [],
            "retrieved_context": "",
            "tools_output": {}
        }
    )

# =====================================================
# FASTAPI ENDPOINT
# =====================================================

@app.post("/triage")

def triage(
    request: TriageRequest
):

    result = run_triage(
        request.patient_id,
        request.patient_input
    )

    return {
        "severity":
        result["severity"],

        "route":
        result["route"],

        "confidence":
        result["confidence"],

        "recommendation":
        result["recommendation"],

        "decision":
        result["final_decision"]
    }

# =====================================================
# HEALTH CHECK
# =====================================================

@app.get("/")

def health():

    return {
        "message":
        "MediRoute Running Successfully"
    }
