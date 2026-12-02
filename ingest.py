# ==========================================================
# ingest.py - PASOS 2 y 3: Preparación de datos, embeddings y base vectorial
# Carga los documentos del gimnasio, los corta en chunks,
# los convierte en vectores con Gemini y los guarda en FAISS.
# ==========================================================

import os                                   # Para leer variables de entorno (la API key)
from pathlib import Path                    # Para manejar rutas de carpetas y archivos de forma cómoda
from dotenv import load_dotenv              # Para cargar el archivo .env

from langchain_community.document_loaders import PyPDFLoader, TextLoader   # Loaders: uno lee PDF y otro lee TXT
from langchain_text_splitters import RecursiveCharacterTextSplitter        # Splitter: corta el texto en chunks
from langchain_google_genai import GoogleGenerativeAIEmbeddings            # Modelo de embeddings de Gemini
from langchain_community.vectorstores import FAISS                         # FAISS: base de datos vectorial local

load_dotenv()                               # Carga las variables del .env (GOOGLE_API_KEY)

DOCS_DIR = Path("docs")                     # Carpeta donde están los documentos del gimnasio
CHUNK_SIZE = 500                            # Tamaño máximo de cada chunk, en caracteres
CHUNK_OVERLAP = 50                          # Caracteres que se repiten entre un chunk y el siguiente (para no cortar ideas por la mitad)
EMBEDDING_MODEL = "models/gemini-embedding-001"   # Modelo de embeddings de Gemini (multilingüe, anda bien en español)
INDEX_DIR = "faiss_index"                   # Carpeta donde se va a guardar el índice FAISS


def cargar_documentos():
    """Carga todos los PDF y TXT de la carpeta docs/ y devuelve una lista de documentos."""
    documentos = []                                         # Lista vacía donde se van a ir guardando los documentos

    for archivo in DOCS_DIR.iterdir():                      # Recorre cada archivo de la carpeta docs/
        if archivo.suffix == ".pdf":                        # Si el archivo es un PDF...
            loader = PyPDFLoader(str(archivo))              # ...usa el loader de PDF
        elif archivo.suffix == ".txt":                      # Si es un TXT...
            loader = TextLoader(str(archivo), encoding="utf-8")  # ...usa el loader de texto (utf-8 para que lea bien tildes y ñ)
        else:                                               # Si es otro tipo de archivo...
            continue                                        # ...lo saltea

        docs_archivo = loader.load()                        # Lee el archivo (un PDF devuelve un documento por página)
        documentos.extend(docs_archivo)                     # Agrega esos documentos a la lista general
        print(f"Cargado: {archivo.name} ({len(docs_archivo)} documento/s)")  # Muestra qué archivo cargó

    return documentos                                       # Devuelve todos los documentos cargados


def dividir_en_chunks(documentos):
    """Corta los documentos en chunks más chicos."""
    splitter = RecursiveCharacterTextSplitter(              # Crea el splitter
        chunk_size=CHUNK_SIZE,                              # Tamaño máximo de cada chunk
        chunk_overlap=CHUNK_OVERLAP,                         # Superposición entre chunks
        separators=["\n\n", "\n", ". ", " ", ""],           # Dónde prefiere cortar, en orden: párrafos, líneas, oraciones, palabras
    )
    chunks = splitter.split_documents(documentos)           # Corta todos los documentos en chunks
    return chunks                                           # Devuelve la lista de chunks


def crear_modelo_embeddings():
    """Crea el modelo que convierte texto en vectores."""
    return GoogleGenerativeAIEmbeddings(                    # Crea el modelo de embeddings de Gemini
        model=EMBEDDING_MODEL,                              # Qué modelo usar
        google_api_key=os.getenv("GOOGLE_API_KEY"),         # La API key que está en el .env
    )


# Este bloque se ejecuta solo si corrés este archivo directamente (python ingest.py)
if __name__ == "__main__":
    print("=== 1. Cargando documentos ===")
    documentos = cargar_documentos()                        # Carga los 4 archivos
    print(f"Total de documentos cargados: {len(documentos)}\n")

    print("=== 2. Dividiendo en chunks ===")
    chunks = dividir_en_chunks(documentos)                  # Los corta en chunks
    print(f"Total de chunks: {len(chunks)}")
    print("\nEjemplo de chunk:")
    print("-" * 50)                                         # Imprime una línea separadora
    print(chunks[0].page_content)                           # Muestra el texto del primer chunk
    print("-" * 50)
    print("Metadata (de dónde salió):", chunks[0].metadata) # Muestra de qué archivo y página viene ese chunk

    print("\n=== 3. Probando embeddings ===")
    embeddings = crear_modelo_embeddings()                  # Crea el modelo de embeddings
    vector = embeddings.embed_query(chunks[0].page_content) # Convierte el primer chunk en un vector
    print(f"El chunk se convirtió en un vector de {len(vector)} números")  # Cantidad de números del vector
    print("Primeros 5 números:", vector[:5])                # Muestra solo los primeros 5 para no llenar la pantalla

    # ===== PASO 3: Configuración de la base de datos vectorial =====
    print("\n=== 4. Creando la base vectorial FAISS ===")
    vector_store = FAISS.from_documents(chunks, embeddings) # Convierte TODOS los chunks en vectores y los guarda en un índice FAISS
    vector_store.save_local(INDEX_DIR)                      # Guarda el índice en una carpeta, para no tener que recalcular los embeddings cada vez
    print(f"Índice guardado en la carpeta '{INDEX_DIR}' con {vector_store.index.ntotal} vectores")  # ntotal = cantidad de vectores guardados

    print("\n=== 5. Probando una búsqueda ===")
    pregunta = "¿Hay clases de yoga en Malvín?"              # Pregunta de prueba
    resultados = vector_store.similarity_search_with_score(pregunta, k=3)  # Busca los 3 chunks más parecidos a la pregunta, con su puntaje
    print(f"Pregunta: {pregunta}\n")
    for i, (doc, score) in enumerate(resultados, start=1):  # Recorre los resultados numerándolos desde 1
        print(f"--- Resultado {i} (distancia: {score:.3f}) ---")  # Distancia: cuanto MÁS CHICA, más parecido es el chunk a la pregunta
        print("Fuente:", doc.metadata.get("source"))        # De qué archivo salió el chunk
        print(doc.page_content[:200], "...\n")              # Muestra los primeros 200 caracteres del chunk
