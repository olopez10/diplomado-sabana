from pathlib import Path

from langchain_core.messages import SystemMessage, HumanMessage
from mcp.server import MCPServer


import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from Configuracion_Teach import modelo

# 1. Crear el servidor MCP
mcp = MCPServer("Chat")


# 2. Herramienta de chat normal
@mcp.tool()
def consultar_chat(pregunta: str) -> str:
    """
    Responde preguntas generales utilizando un LLM.
    Útil para definiciones, explicaciones y conversaciones breves.
    """

    llm = modelo()
    system_prompt = "Responde brevemente a la solicitud."

    respuesta = llm.invoke([
        SystemMessage(content=system_prompt),
        HumanMessage(content=pregunta)
    ])

    return respuesta.content


# 3. Herramienta de chat thinking
@mcp.tool()
def chat_thinking(pregunta: str) -> str:
    """
    Responde preguntas complejas mediante un análisis,
    la elaboración de un plan y una respuesta detallada.
    """

    llm = modelo()
    # Primera llamada: identificar el objetivo y las restricciones.
    analisis = llm.invoke([
        SystemMessage(
            content="Identifica el objetivo y las restricciones. No respondas todavía."
        ),
        HumanMessage(content=pregunta)
    ]).content

    # Segunda llamada: elaborar un plan.
    plan = llm.invoke([
        SystemMessage(
            content="Propón un plan breve de máximo tres pasos."
        ),
        HumanMessage(
            content=f"Pregunta: {pregunta}\nAnálisis: {analisis}"
        )
    ]).content

    # Tercera llamada: generar la respuesta final.
    respuesta = llm.invoke([
        SystemMessage(
            content="Responde al usuario de forma clara usando el plan."
        ),
        HumanMessage(
            content=f"Pregunta: {pregunta}\n"
                    f"Análisis: {analisis}\n"
                    f"Plan: {plan}"
        )
    ]).content

    return respuesta


# 4. Ejecutar el servidor MCP
if __name__ == "__main__":
    mcp.run(transport="stdio")
