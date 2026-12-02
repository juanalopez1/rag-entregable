# ==========================================================
# app.py - PASO 5: Interfaz del chatbot con Streamlit
# Se ejecuta con: streamlit run app.py
# ==========================================================

import time                                                 # Para medir cuánto tarda cada respuesta
import streamlit as st                                      # Streamlit: interfaz web con Python
from langchain_core.messages import HumanMessage, AIMessage # Tipos de mensaje para el historial
from rag import crear_cadena, preguntar                     # Importa de rag.py la función que arma la cadena y la que pregunta con reintentos

MAX_MENSAJES_MEMORIA = 6                                    # Cuántos mensajes anteriores se le pasan al modelo (3 preguntas + 3 respuestas)

# ---------- Configuración de la página ----------
st.set_page_config(page_title="Salvaje Life Fitness - Asistente", page_icon="🏋️")  # Título y ícono de la pestaña del navegador
st.title("🏋️ Asistente de Salvaje Life Fitness")            # Título grande
st.caption("Preguntame sobre precios, sedes, horarios, clases, reservas y reglamento.")  # Texto chico debajo del título


# ---------- Cargar la cadena una sola vez ----------
@st.cache_resource                                          # Guarda el resultado en caché: no vuelve a cargar FAISS en cada mensaje
def cargar_cadena():
    return crear_cadena()                                   # Arma la cadena RAG


cadena = cargar_cadena()                                    # Obtiene la cadena (la primera vez la crea, después la reutiliza)


# ---------- Memoria de la conversación ----------
# st.session_state guarda datos mientras la pestaña esté abierta (Streamlit re-ejecuta el script en cada mensaje)
if "mensajes" not in st.session_state:                      # Si es la primera vez que se abre la app...
    st.session_state.mensajes = [                           # ...crea la lista de mensajes con un saludo inicial
        {"role": "assistant", "content": "¡Hola! Soy el asistente de Salvaje Life Fitness. ¿En qué te puedo ayudar?"}
    ]


# ---------- Barra lateral ----------
with st.sidebar:                                            # Todo lo que está adentro va en la barra lateral
    st.header("Salvaje Life Fitness")                       # Título de la barra lateral
    st.write("📍 Cordón · Sayago · Malvín")                  # Sedes
    st.write("⏰ Lun a vie 7 a 23 h · Sáb 8 a 18 h")         # Horario
    st.write("📱 Instagram: @salvaje_life_fitness")          # Contacto
    if st.button("🗑️ Nueva conversación"):                  # Botón para borrar la memoria
        st.session_state.mensajes = st.session_state.mensajes[:1]  # Deja solo el saludo inicial
        st.rerun()                                          # Recarga la app para que se vea limpia


# ---------- Mostrar los mensajes anteriores ----------
for mensaje in st.session_state.mensajes:                   # Recorre todos los mensajes guardados
    with st.chat_message(mensaje["role"]):                  # Crea una burbuja de chat (usuario o asistente)
        st.markdown(mensaje["content"])                     # Muestra el texto del mensaje


# ---------- Nueva pregunta ----------
pregunta = st.chat_input("Escribí tu pregunta...")          # Caja de texto para escribir; devuelve el texto cuando se envía

if pregunta:                                                # Si el usuario envió algo...
    with st.chat_message("user"):                           # ...muestra la burbuja del usuario
        st.markdown(pregunta)

    # Convierte los últimos mensajes guardados al formato que entiende LangChain (sin el saludo inicial)
    historial = []                                          # Lista vacía para el historial
    for m in st.session_state.mensajes[1:][-MAX_MENSAJES_MEMORIA:]:  # Toma los últimos N mensajes, salteando el saludo
        if m["role"] == "user":                             # Si lo dijo el usuario...
            historial.append(HumanMessage(content=m["content"]))  # ...es un HumanMessage
        else:                                               # Si lo dijo el bot...
            historial.append(AIMessage(content=m["content"]))     # ...es un AIMessage

    with st.chat_message("assistant"):                      # Burbuja del asistente
        with st.spinner("Pensando..."):                     # Muestra "Pensando..." mientras espera
            inicio = time.time()                            # Guarda la hora de inicio
            try:                                            # Intenta responder...
                resultado = preguntar(cadena, pregunta, historial)  # Ejecuta la cadena RAG (con reintentos)
            except Exception:                               # Si falló incluso después de reintentar...
                resultado = None                            # ...marca que no hay resultado
            duracion = time.time() - inicio                 # Calcula cuántos segundos tardó

        if resultado is None:                               # Si hubo un error...
            respuesta = "Perdón, tuve un problema técnico. ¿Me repetís la pregunta en un ratito?"  # ...mensaje amable
            st.markdown(respuesta)                          # Lo muestra
        else:                                               # Si salió bien...
            respuesta = resultado["answer"]                 # Texto de la respuesta
            st.markdown(respuesta)                          # Muestra la respuesta

        with st.expander(f"Fuentes consultadas · {duracion:.1f} s"):  # Sección desplegable con las fuentes y el tiempo
            for doc in (resultado["context"] if resultado else []):  # Recorre los chunks que usó (ninguno si hubo error)
                archivo = doc.metadata.get("source", "").replace("\\", "/").split("/")[-1]  # Solo el nombre del archivo, sin la carpeta
                pagina = doc.metadata.get("page")           # Número de página (solo existe en los PDF)
                ubicacion = f" (pág. {pagina + 1})" if pagina is not None else ""  # Las páginas empiezan en 0, por eso +1
                st.markdown(f"**{archivo}{ubicacion}**")    # Nombre del archivo en negrita
                st.caption(doc.page_content[:250] + "...")  # Primeros 250 caracteres del chunk

    # Guarda la pregunta y la respuesta en la memoria
    st.session_state.mensajes.append({"role": "user", "content": pregunta})
    st.session_state.mensajes.append({"role": "assistant", "content": respuesta})
