import os
from pathlib import Path
from typing import TypedDict

from dotenv import load_dotenv
from langchain_openrouter import ChatOpenRouter
from langchain_core.messages import SystemMessage, HumanMessage
from langgraph.graph import StateGraph, START, END


# 1. Conectarnos a OpenRouter usando el mismo .env de los chats.
load_dotenv(Path(__file__).resolve().parent / "secrets" / ".env")

llm = ChatOpenRouter(
    api_key=os.environ["OPENROUTER_API_KEY"],
    model=os.environ["LLM_MODEL"],
)

grafo = StateGraph(Estado)

grafo.add_node("orquestador", orquestador)
grafo.add_node("A", A)
grafo.add_node("B", B)
grafo.add_node("C", C)

grafo.add_edge(START, "orquestador")

grafo.add_conditional_edges(
    "orquestador",
    seleccionar_agente,
    {"A": "A", "B": "B", "C": "C", "FIN": END}
)

grafo.add_edge("A", "orquestador")

grafo.add_conditional_edges(
    "B",
    seleccionar_agente,
    {"A": "A", "C": "C", "FIN": END}
)

grafo.add_conditional_edges(
    "C",
    seleccionar_agente,
    {"B": "B", "FIN": END}
)

agente = grafo.compile()