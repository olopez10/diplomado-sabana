import os
from pathlib import Path
from typing import TypedDict
from dotenv import load_dotenv
from langchain_openrouter import ChatOpenRouter
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import StateGraph, START, END

load_dotenv(Path(__file__).resolve().parent / "secrets" / ".env")

llm = ChatOpenRouter(
    api_key=os.environ["OPENROUTER_API_KEY"],
    model=os.environ["LLM_MODEL"],
)
class Estado(TypedDict, total=False):
    prompt_usuario: str
    especializado: str
    respuesta: str

Orquestador= SystemMessage(content="### IDENTIDAD: Eres un experto clasificador de intenciones.### OBJETIVO: Debes interpretar correctamente la intención del cliente  y clasificarla en 2 intenciones posibles. Si la intención del usuario es generar una consulta de algún tema, clasificalo como DOCUMENTAL, pero si el usuario requiere hacer un análisis, clasificalo como ANALISTA")
documental= SystemMessage(content="###IDENTIDAD: Eres un especialista resolviendo consultas de los usuarios con base a la información suministrada.###OBJETIVO: Debes resolver la consulta del usuario usando la información que tienes en tu base de conocimiento. Responde de manera clara y resumida.")
analista= SystemMessage(content="###IDENTIDAD: Eres un experto analizando información que solicita un usuario.###OBJETIVO: Analiza la información que esta solicitando el cliente y genera una respuesta clara y coherente con términos técnicos del análisis realizado. Response 1-) Problema, 2-) Información faltante, 3-) dos recomendaciones.")

def orquestador(estado: Estado):
    user = estado["prompt_usuario"]
    system_orquestador= Orquestador
    mensaje_usuario= HumanMessage(content=user)
    respuesta_llm=llm.invoke([system_orquestador,mensaje_usuario])
    seleccion = str(respuesta_llm.content).strip().capitalize()

    if seleccion not in ["Documental", "Analista"]:
        seleccion = "Analista"
    return {"especializado": seleccion}

def Analista(estado: Estado):
    user = estado["prompt_usuario"]
    system_analista= analista
    mensaje_usuario= HumanMessage(content=user)
    respuesta_llm= llm.invoke([system_analista,mensaje_usuario])
    return {"respuesta": respuesta_llm.content}

def Documental(estado: Estado):
    user = estado["prompt_usuario"]
    system_documental= documental
    mensaje_usuario= HumanMessage(content=user)
    respuesta_llm= llm.invoke([system_documental,mensaje_usuario])
    return {"respuesta": respuesta_llm.content}

### función de enrutamiento grafo condicional
def seleccionar_agente(estado:Estado):
    return estado["especializado"]

grafo = StateGraph(Estado)
grafo.add_node("orquestador", orquestador)
grafo.add_node("Documental", Documental)
grafo.add_node("Analista", Analista)
grafo.add_edge(START, "orquestador")

grafo.add_conditional_edges(
"orquestador",
seleccionar_agente,
{"Documental": "Documental", "Analista": "Analista"}
)
grafo.add_edge("Documental", END)
grafo.add_edge("Analista", END)
agente= grafo.compile()

while True:
    usuario = input("Usuario: ").strip()
    if usuario.lower() == "salir":
        break
    if not usuario:
        continue
    resultado = agente.invoke({"prompt_usuario": usuario})
    print("Agente seleccionado:", resultado["especializado"])
    print("Respuesta:", resultado["respuesta"])

