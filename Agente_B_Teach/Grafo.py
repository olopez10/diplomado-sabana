from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from Configuracion_Teach import modelo
from Agente_B_Teach.Especialistas.Correo import correo
from Agente_B_Teach.Especialistas.Calendario import calendario


# 1. El estado se comparte entre los nodos durante una consulta.
class Estado(TypedDict):
    prompt_usuario: str
    especializado: str
    respuesta: str  # Respuestas acumuladas de los especialistas.


# 2. El orquestador selecciona un nodo cada vez.
METAPROMPT = """Eres el orquestador B. Elige el siguiente especialista:
CORREO: leer, redactar, crear borradores o enviar correos.
CALENDARIO: consultar disponibilidad o crear eventos.
Clasifica únicamente la solicitud actual de A. Devuelve una sola etiqueta:
CORREO o CALENDARIO. No agregues explicaciones ni respuestas al usuario."""


async def orquestador(estado):
    mensaje = await modelo().ainvoke([
        ("system", METAPROMPT),
        ("human", f"Solicitud original: {estado['prompt_usuario']}\n"
                  f"Respuestas anteriores: {estado['respuesta']}")
    ])
    texto = mensaje.content
    if not isinstance(texto, str):
        texto = "".join(b.get("text", "") for b in texto
                        if isinstance(b, dict) and b.get("type") == "text")
    especializado = texto.strip().upper()
    if especializado not in ("CORREO", "CALENDARIO"):
        raise ValueError(f"Especialista no válido: {especializado}")
    print("Orquestador B:", especializado)
    return {"especializado": especializado}


# 3. Los nodos ejecutan un especialista y conservan su respuesta.
def crear_grafo(sesion_correo, sesion_calendario):
    async def nodo_correo(estado):
        solicitud = f"Solicitud original: {estado['prompt_usuario']}\n" \
                    f"Respuestas anteriores: {estado['respuesta']}"
        respuesta = await correo(solicitud, sesion_correo)
        return {"respuesta": estado["respuesta"] + f"\nCORREO: {respuesta}"}

    async def nodo_calendario(estado):
        solicitud = f"Solicitud original: {estado['prompt_usuario']}\n" \
                    f"Respuestas anteriores: {estado['respuesta']}"
        respuesta = await calendario(solicitud, sesion_calendario)
        return {"respuesta": estado["respuesta"] + f"\nCALENDARIO: {respuesta}"}

    # 4. Conexiones explícitas del grafo.
    grafo = StateGraph(Estado)
    grafo.add_node("Orquestador", orquestador)
    grafo.add_node("CORREO", nodo_correo)
    grafo.add_node("CALENDARIO", nodo_calendario)

    grafo.add_edge(START, "Orquestador")
    grafo.add_conditional_edges(
        "Orquestador",
        lambda estado: estado["especializado"],
        {"CORREO": "CORREO", "CALENDARIO": "CALENDARIO"}
    )

    grafo.add_edge("CORREO", END)
    grafo.add_edge("CALENDARIO", END)
    return grafo.compile()


# 5. Iniciar el servidor A2A.
if __name__ == '__main__':
    from Configuracion_Teach import URL_B
    from A2A_Teach.Protocolo import servir
    from Composio_Services_Teach.Conexion import conectar

    sesiones = []
    try:
        sesiones.append(conectar('gmail'))
        sesiones.append(conectar('googlecalendar'))
        grafo = crear_grafo(*sesiones)
        servir(grafo, 'Agente B', 'Productividad y ejecución', URL_B, [
            ('correo', 'Correo', 'Leer, redactar y enviar correos.'),
            ('calendario', 'Calendario', 'Consultar disponibilidad y agendar reuniones.')
        ])
    finally:
        for sesion in sesiones:
            sesion.delete()
