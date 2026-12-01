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

system_orquestador = """
    Eres un clasificador de agentes especializados. Dada la instrucción del usuario, identifica si la
    consulta del cliente se puede responder de manera rapida o si la consulta requiere de un analisis mas profundo
    Si la consulta se puede responder de manera rapida, clasifica la intención como RAPIDA, si la consulta del 
    usuario requiere de un analisis profundo, clasifica la intención como THINKING
    RAPIDA: Cuando la consulta se puede responder de forma clara y directa sin analis previo.
    THINKING: Cuando la consulta es mas profunda y requiere de analisis mas detallados y precisos.
"""

system_RAPIDA = """
    Eres un especialista dando respuestas claras, rapidas y sin conocimiento profundo
    ejemplo: definiciónes de palabras del diccionario, consultas de cultura general, operaciones matematicas basicas.
    Responde de manera clara y resumida no te extiendas."""

#### PROMPTS THINKING:

system_analizador="""IDENTIDAD: Eres analítico y buen observador. Tienes un nivel excelente orientado en los detalles. 
OBJETIVO: El usuario te entregara una consulta de cualquier situación que presente, debes analizarla con todos los detalles posibles, no debes omitir ninguna situación
importante.RESTRICCIONES:* Debes ser objetivo en cada análisis.
* Debes considerar todos los escenarios posibles de acuerdo a la solicitud.
* No debes argumentar ninguna respuesta final hacia el usuario.
* Debes manejar la información de manera ordenada.
* Debes priorizar cada situación.* Lo que no sea relevante descártalo."""

system_planeador= """IDENTIDAD: Eres un experto en planeación y ejecución de diferentes situaciones. 
OBJETIVO: Debes realizar una planeación detalla y bien estructurada para que finalmente la ejecución salga de manera perfecta.
RESTRICCIONES: * Cada planeación debes hacerla con lineamientos de calidad. 
* Debes considerar todos los escenarios posibles de acuerdo a la solicitud. 
* No debes argumentar ninguna respuesta final hacia el usuario. 
* Debes manejar la información de manera ordenada. 
* Debes priorizar cada situación. 
* Lo que no sea relevante descártalo"""

system_respuesta= """IDENTIDAD: Eres un experto en redacción de respuestas hacia un usuario final. 
OBJETIVO: Debes organizar las respuestas hacia un usuario final. 
RESTRICCIONES: *Las respuestas deben ser claras y coherentes. 
*las respuestas deben estar bien fundamentadas de acuerdo a la planeación. 
*Debes generar respuestas enfocadas y objetivas. 
*No debes extenderte en las respuestas, siempre debes ser especifico."""

class Estado(TypedDict, total=False):
    prompt_usuario: str
    orquestador: str
    especialista: str

def orquestador(estado: Estado):
    usuario = estado["prompt_usuario"]
    instruccion_orquestador = SystemMessage(content=system_orquestador)
    solicitud_usuario = HumanMessage(content=usuario)
    respuesta_llm = llm.invoke([instruccion_orquestador, solicitud_usuario])
    respuesta_llm = str(respuesta_llm.content).strip().capitalize()

    if respuesta_llm not in ["Rapida", "Thinking"]:
        respuesta_llm = "Thinking"

    return {"orquestador": respuesta_llm}

def RAPIDA(estado: Estado):
    usuario = estado["prompt_usuario"]
    instrucciones_RAPIDA= SystemMessage(content=system_RAPIDA)
    solicitud_usuario= HumanMessage(content=usuario)
    respuesta_llm= llm.invoke([instrucciones_RAPIDA, solicitud_usuario])
    respuesta_llm= str(respuesta_llm.content).strip().capitalize()
    return {"especialista": respuesta_llm}

def thinking(estado: Estado):
    usuario = estado["prompt_usuario"]
    instrucciones_analizador = SystemMessage(content=system_analizador)
    solicitud_usuario = HumanMessage(content=usuario)
    respuesta_analizador= llm.invoke([instrucciones_analizador, solicitud_usuario])
    respuesta_analizador= str(respuesta_analizador.content).strip().capitalize()
    instrucciones_planeador = SystemMessage(content=system_planeador)
    respuesta_planeador= llm.invoke([instrucciones_planeador, solicitud_usuario] + [respuesta_analizador])
    respuesta_planeador= str(respuesta_planeador.content).strip().capitalize()
    instrucciones_respuesta= SystemMessage(content=system_respuesta)
    respuesta_llm= llm.invoke([instrucciones_respuesta, solicitud_usuario] + [respuesta_planeador])
    respuesta_llm= str(respuesta_llm.content).strip().capitalize()
    return {"especialista": respuesta_llm}

def seleccionar_agente(estado:Estado):
    return estado["orquestador"]

grafo = StateGraph(Estado)
grafo.add_node("orquestador", orquestador)
grafo.add_node("RAPIDA", RAPIDA)
grafo.add_node("thinking", thinking)
grafo.add_edge(START, "orquestador")
grafo.add_conditional_edges(
"orquestador",
seleccionar_agente,
{"Rapida": "RAPIDA", "Thinking": "thinking"}
)
grafo.add_edge("RAPIDA", END)
grafo.add_edge("thinking", END)
agente= grafo.compile()
while True:
    usuario = input("Usuario: ").strip()
    if usuario.lower() == "salir":
        break
    if not usuario:
        continue
    resultado = agente.invoke({"prompt_usuario": usuario})
    print("Agente seleccionado:", resultado["orquestador"])
    print("Respuesta:", resultado["especialista"])

#print(Analista("Quiero que me indiques que es la ingenieria electronica"))