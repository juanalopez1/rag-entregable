# ==========================================================
# rag.py - PASO 4: Desarrollo del sistema RAG
# Carga el índice FAISS, arma el prompt y conecta todo con Gemini.
# Se puede probar solo desde la terminal: python rag.py
# ==========================================================

import os                                                   # Para leer variables de entorno (la API key)
import time                                                 # Para esperar unos segundos entre reintentos
from dotenv import load_dotenv                              # Para cargar el archivo .env

from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings  # LLM de chat y embeddings de Gemini
from langchain_community.vectorstores import FAISS          # Para abrir el índice FAISS que guardó ingest.py
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder  # Plantillas de prompt; MessagesPlaceholder = lugar para el historial
from langchain_core.messages import HumanMessage, AIMessage # Tipos de mensaje: lo que dice el usuario (Human) y lo que responde el bot (AI)
from langchain_core.runnables import RunnableLambda         # Convierte una función común de Python en un paso de la cadena
from langchain_classic.chains import create_retrieval_chain # Cadena RAG completa (buscar + responder)
from langchain_classic.chains.combine_documents import create_stuff_documents_chain          # Cadena que mete los chunks en el prompt y llama al LLM

load_dotenv()                                               # Carga la GOOGLE_API_KEY del .env

# ---------- Parámetros principales (anotalos para el apéndice del informe) ----------
INDEX_DIR = "faiss_index"                                   # Carpeta donde ingest.py guardó el índice
EMBEDDING_MODEL = "models/gemini-embedding-001"             # Tiene que ser EL MISMO modelo que se usó para crear el índice
LLM_MODEL = "gemini-3.5-flash-lite"                         # Modelo de Gemini que redacta las respuestas (gemini-2.5-flash ya no está disponible para cuentas nuevas)
TEMPERATURE = 0.2                                           # Baja = respuestas precisas. OJO: gemini-3.5-flash-lite la ignora (usa valores fijos)
K = 4                                                       # Cantidad de chunks que trae el retriever en cada pregunta


# ---------- Prompt 1: reformular la pregunta usando el historial ----------
# Sirve para preguntas de seguimiento. Ej: "¿Hay yoga en Cordón?" y después "¿y en Malvín?".
# "¿y en Malvín?" sola no se entiende; este prompt la convierte en "¿Hay yoga en Malvín?".
PROMPT_REFORMULAR = ChatPromptTemplate.from_messages([     # Crea un prompt hecho de varios mensajes
    ("system",                                              # Mensaje de sistema: instrucciones para el modelo
     "Dado el historial de la conversación y la última pregunta del usuario, "
     "reformulá la pregunta para que se entienda sola, sin necesidad del historial. "
     "NO la respondas: solo reformulala si hace falta, y si no, devolvela tal cual."),
    MessagesPlaceholder("chat_history"),                    # Acá se insertan los mensajes anteriores de la conversación
    ("human", "{input}"),                                   # Acá va la pregunta nueva del usuario
])

# ---------- Prompt 2: responder usando los chunks recuperados (ingeniería de prompts) ----------
PROMPT_RESPUESTA = ChatPromptTemplate.from_messages([
    ("system",
     "Sos el asistente virtual de atención al cliente de Salvaje Life Fitness, "
     "un centro de entrenamiento de Montevideo con sedes en Cordón, Sayago y Malvín.\n\n"
     "Reglas:\n"
     "1. Respondé SOLO con la información del contexto de abajo. No inventes datos.\n"
     "2. Si la respuesta no está en el contexto, decí que no tenés esa información y "
     "sugerí escribir por mensaje directo al Instagram @salvaje_life_fitness o consultar en recepción.\n"
     "3. No des rutinas personalizadas ni consejos médicos o de nutrición: derivá a los entrenadores.\n"
     "4. Respondé en español rioplatense (usá 'vos'), de forma breve, clara y amable.\n"
     "5. Si la respuesta incluye horarios o varias opciones, usá una lista corta.\n\n"
     "Contexto:\n{context}"),                               # {context} se reemplaza por los chunks que encontró el retriever
    MessagesPlaceholder("chat_history"),                    # Historial, para que el bot recuerde lo que se habló
    ("human", "{input}"),                                   # La pregunta del usuario
])


def extraer_texto(mensaje):
    """Devuelve el texto de la respuesta de Gemini, venga como texto plano o como lista de bloques."""
    contenido = mensaje.content                             # Contenido de la respuesta del modelo
    if isinstance(contenido, str):                          # Si ya es texto plano...
        return contenido                                    # ...lo devuelve tal cual
    partes = []                                             # Si es una lista de bloques, junta las partes de texto acá
    for bloque in contenido:                                # Recorre cada bloque
        if isinstance(bloque, str):                         # Si el bloque es texto...
            partes.append(bloque)                           # ...lo agrega
        elif isinstance(bloque, dict) and bloque.get("type") == "text":  # Si es un bloque de tipo "text"...
            partes.append(bloque.get("text", ""))           # ...agrega su texto (ignora bloques internos como firmas o "thinking")
    return "".join(partes)                                  # Une todas las partes en un solo texto


def crear_cadena():
    """Arma y devuelve la cadena RAG completa, lista para usar."""
    embeddings = GoogleGenerativeAIEmbeddings(              # Modelo de embeddings (para convertir la pregunta en vector)
        model=EMBEDDING_MODEL,
        google_api_key=os.getenv("GOOGLE_API_KEY"),
    )
    vector_store = FAISS.load_local(                        # Abre el índice FAISS guardado en disco
        INDEX_DIR,
        embeddings,
        allow_dangerous_deserialization=True,               # Necesario para abrir un índice local; es seguro porque lo creaste vos
    )
    retriever = vector_store.as_retriever(search_kwargs={"k": K})  # Convierte FAISS en un buscador que trae los K chunks más parecidos

    llm = ChatGoogleGenerativeAI(                           # El LLM que redacta la respuesta
        model=LLM_MODEL,
        temperature=TEMPERATURE,
        google_api_key=os.getenv("GOOGLE_API_KEY"),
    )

    def reformular(entrada):
        """Si hay historial, le pide a Gemini que reescriba la pregunta para que se entienda sola."""
        if not entrada["chat_history"]:                     # Si no hay historial (primera pregunta)...
            return entrada["input"]                         # ...usa la pregunta tal cual, sin llamar al modelo
        mensajes = PROMPT_REFORMULAR.format_messages(**entrada)  # Arma el prompt con el historial y la pregunta nueva
        respuesta = llm.invoke(mensajes)                    # Le pide a Gemini la pregunta reformulada
        texto = extraer_texto(respuesta).strip()            # Saca el texto limpio (sin importar el formato que devuelva Gemini)
        print(f"[Pregunta reformulada: {texto}]")           # Muestra en la terminal cómo quedó (útil para el informe)
        return texto or entrada["input"]                    # Si vino vacía, usa la pregunta original

    # Retriever con memoria: primero reformula la pregunta y después busca en FAISS
    retriever_con_memoria = RunnableLambda(reformular) | retriever  # El "|" encadena: la salida de reformular entra al retriever
    cadena_respuesta = create_stuff_documents_chain(llm, PROMPT_RESPUESTA)  # Mete los chunks en {context} y le pide la respuesta al LLM
    cadena_rag = create_retrieval_chain(retriever_con_memoria, cadena_respuesta)  # Une todo: reformular → buscar → responder
    return cadena_rag                                       # Devuelve la cadena lista


def preguntar(cadena, pregunta, historial, intentos=3):
    """Ejecuta la cadena y, si Google devuelve un error temporal (ej. 500), reintenta."""
    for intento in range(1, intentos + 1):                  # Prueba hasta 'intentos' veces (1, 2, 3)
        try:                                                # Intenta ejecutar la cadena...
            return cadena.invoke({"input": pregunta, "chat_history": historial})  # ...y si sale bien, devuelve el resultado
        except Exception as error:                          # Si hubo un error...
            print(f"[Intento {intento} falló: {error}]")    # ...lo muestra en la terminal (útil para el informe)
            if intento == intentos:                         # Si era el último intento...
                raise                                       # ...se rinde y deja pasar el error
            time.sleep(2 * intento)                         # Espera 2, 4... segundos antes de reintentar (darle tiempo al servidor)


# ---------- Prueba desde la terminal (python rag.py) ----------
if __name__ == "__main__":
    cadena = crear_cadena()                                 # Arma la cadena
    historial = []                                          # Lista donde se guarda la conversación (memoria)
    print("Chatbot Salvaje Life Fitness (escribí 'salir' para terminar)\n")

    while True:                                             # Repite hasta que el usuario escriba "salir"
        pregunta = input("Vos: ")                           # Lee la pregunta desde la terminal
        if pregunta.strip().lower() == "salir":             # Si escribió "salir"...
            break                                           # ...corta el bucle

        try:                                                # Intenta responder...
            resultado = preguntar(cadena, pregunta, historial)  # Ejecuta la cadena RAG (con reintentos)
        except Exception:                                   # Si falló incluso después de reintentar...
            print("\nBot: Perdón, tuve un problema técnico. ¿Me repetís la pregunta en un ratito?\n")
            continue                                        # ...vuelve a pedir una pregunta en vez de cerrar el programa
        respuesta = resultado["answer"]                     # Texto de la respuesta del LLM
        print(f"\nBot: {respuesta}")

        fuentes = {doc.metadata.get("source") for doc in resultado["context"]}  # Archivos de donde salieron los chunks (set = sin repetidos)
        print(f"(Fuentes: {', '.join(fuentes)})\n")         # Muestra las fuentes usadas

        historial.append(HumanMessage(content=pregunta))    # Guarda la pregunta en la memoria
        historial.append(AIMessage(content=respuesta))      # Guarda la respuesta en la memoria
