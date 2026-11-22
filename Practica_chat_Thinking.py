import os
from pathlib import Path

from dotenv import load_dotenv
#from langchain_openrouter import ChatOpenRouter
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage
load_dotenv(Path(__file__).resolve().parent / "secrets" / ".env")

#llm = ChatOpenRouter(
    #api_key=os.environ["OPENROUTER_API_KEY"],
    #model=os.environ["LLM_MODEL"],
#)
llm = ChatOpenAI(
    api_key=os.environ["OPENIA_API_KEY"],
    model=os.environ["LLM_MODEL"],
)

USAR_MEMORIA= True
historial= []
resumen=""

systema_analizador=SystemMessage(content="IDENTIDAD: Eres analítico y buen observador. Tienes un nivel excelente orientado en los detalles. OBJETIVO: El usuario te entregara una consulta de cualquier situación que presente, debes analizarla con todos los detalles posibles, no debes omitir ninguna situación importante.RESTRICCIONES:* Debes ser objetivo en cada análisis.* Debes considerar todos los escenarios posibles de acuerdo a la solicitud.* No debes argumentar ninguna respuesta final hacia el usuario.* Debes manejar la información de manera ordenada.* Debes priorizar cada situación.* Lo que no sea relevante descártalo.")
systema_planeador=SystemMessage(content="IDENTIDAD: Eres un experto en planeación y ejecución de diferentes situaciones. OBJETIVO: Debes realizar una planeación detalla y bien estructurada para que finalmente la ejecución salga de manera perfecta. RESTRICCIONES: * Cada planeación debes hacerla con lineamientos de calidad. * Debes considerar todos los escenarios posibles de acuerdo a la solicitud. * No debes argumentar ninguna respuesta final hacia el usuario. * Debes manejar la información de manera ordenada. * Debes priorizar cada situación. * Lo que no sea relevante descártalo")
systema_respuesta=SystemMessage(content="IDENTIDAD: Eres un experto en redacción de respuestas hacia un usuario final. OBJETIVO: Debes organizar las respuestas hacia un usuario final. RESTRICCIONES: *Las respuestas deben ser claras y coherentes. *las respuestas deben estar bien fundamentadas de acuerdo a la planeación. *Debes generar respuestas enfocadas y objetivas. *No debes extenderte en las respuestas, siempre debes ser especifico.")


while True:

    pregunta_user= input("Que deseas realizar hoy: ").strip()

    if pregunta_user.lower() == "salir":
        print("¡Hasta pronto!")
        break

    if USAR_MEMORIA:

        menssaje_user= HumanMessage(content= pregunta_user)
        respuesta_analizador= llm.invoke([systema_analizador, menssaje_user] + [resumen] + historial)
        respuesta_analizador_aux= respuesta_analizador.content
        print("Respuesta analizador: " + respuesta_analizador_aux)
        respuesta_planeador= llm.invoke([systema_planeador, respuesta_analizador_aux] + [resumen] + historial)
        respuesta_planeador_aux= respuesta_planeador.content
        print("Respuesta planeador: " + respuesta_planeador_aux)
        respuesta_usuario= llm.invoke([systema_respuesta, respuesta_planeador_aux] + [resumen] + historial)
        add_historial= historial.extend([menssaje_user, respuesta_usuario])
        print("Respuesta final usuario:" + respuesta_usuario.content)
    else:
        menssaje_user = HumanMessage(content=pregunta_user)
        respuesta=llm.invoke([mensaje_systema, menssaje_user])
        print(respuesta.content)




