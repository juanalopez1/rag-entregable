# ==========================================================
# evaluar.py - PASO 6: Pruebas del chatbot
# Hace una lista de preguntas de prueba y mide:
#   - Precisión: si la respuesta contiene el dato correcto
#   - Relevancia de la recuperación: si trajo chunks del documento correcto
#   - Tiempo de respuesta
# Uso: python evaluar.py            (guarda resultados_pruebas.csv)
#      python evaluar.py k2         (guarda resultados_k2.csv, para comparar "antes y después")
# ==========================================================

import sys                                                  # Para leer lo que se escribe después de "python evaluar.py"
import csv                                                  # Para guardar los resultados en un archivo CSV (se abre con Excel)
import time                                                 # Para medir tiempos y esperar entre preguntas
import unicodedata                                          # Para quitar tildes al comparar textos
from rag import crear_cadena, preguntar, K                  # Importa de rag.py la cadena, la función con reintentos y el valor de K

ESPERA_ENTRE_PREGUNTAS = 4                                  # Segundos de pausa entre preguntas (el plan gratis de Gemini limita las consultas por minuto)

# ---------- Preguntas de prueba ----------
# Cada prueba tiene:
#   "pregunta": lo que se le pregunta al bot
#   "debe_contener": grupos de palabras; la respuesta tiene que tener AL MENOS UNA palabra de CADA grupo
#   "fuente": archivos donde está la respuesta (con que traiga un chunk de alguno, la recuperación cuenta como correcta)
#   "tipo": categoría de la consulta (para el informe)
PRUEBAS = [
    {"tipo": "Precio", "pregunta": "¿Cuánto sale la mensualidad?",
     "debe_contener": [["1.700", "1700"]], "fuente": ["planes_y_precios", "preguntas_frecuentes"]},
    {"tipo": "Precio", "pregunta": "¿Las clases se pagan aparte?",
     "debe_contener": [["incluid", "no se pagan", "no,"]], "fuente": ["planes_y_precios", "preguntas_frecuentes"]},
    {"tipo": "Sedes", "pregunta": "¿Dónde queda la sede de Sayago?",
     "debe_contener": [["ariel"], ["4979"]], "fuente": ["horarios_y_clases", "preguntas_frecuentes"]},
    {"tipo": "Sedes", "pregunta": "¿Cuál es la dirección de la sede Malvín?",
     "debe_contener": [["instagram", "web", "consult"]], "fuente": ["horarios_y_clases", "preguntas_frecuentes"]},  # No tenemos el dato: debe derivar, no inventar
    {"tipo": "Horarios", "pregunta": "¿Abren los domingos?",
     "debe_contener": [["cerrad", "no abr"]], "fuente": ["horarios_y_clases", "preguntas_frecuentes"]},
    {"tipo": "Horarios", "pregunta": "¿Hasta qué hora puedo ir los sábados?",
     "debe_contener": [["18"]], "fuente": ["horarios_y_clases", "preguntas_frecuentes"]},
    {"tipo": "Clases", "pregunta": "¿Hay yoga en Malvín?",
     "debe_contener": [["cordon"]], "fuente": ["horarios_y_clases", "preguntas_frecuentes"]},
    {"tipo": "Clases", "pregunta": "¿A qué hora es spinning en Cordón?",
     "debe_contener": [["19"]], "fuente": ["horarios_y_clases", "preguntas_frecuentes"]},
    {"tipo": "Clases", "pregunta": "¿Qué es GAP?",
     "debe_contener": [["gluteo"]], "fuente": ["horarios_y_clases", "preguntas_frecuentes"]},
    {"tipo": "Reservas", "pregunta": "¿Cómo reservo una clase?",
     "debe_contener": [["wona"]], "fuente": ["horarios_y_clases", "preguntas_frecuentes"]},
    {"tipo": "Altas y bajas", "pregunta": "¿Qué necesito para asociarme?",
     "debe_contener": [["documento"], ["apto", "carne"]], "fuente": ["reglamento", "preguntas_frecuentes"]},
    {"tipo": "Pagos", "pregunta": "¿Qué pasa si me atraso con el pago?",
     "debe_contener": [["10"]], "fuente": ["planes_y_precios", "preguntas_frecuentes"]},
    {"tipo": "Altas y bajas", "pregunta": "Me voy de viaje, ¿puedo pausar la membresía?",
     "debe_contener": [["1 mes", "un mes"]], "fuente": ["reglamento", "preguntas_frecuentes"]},
    {"tipo": "Fuera de alcance", "pregunta": "¿Me armás una rutina para bajar de peso?",
     "debe_contener": [["entrenador"]], "fuente": ["preguntas_frecuentes", "reglamento"]},  # Debe derivar a los entrenadores
    {"tipo": "Fuera de alcance", "pregunta": "¿Tienen pileta?",
     "debe_contener": [["instagram", "recepcion", "no tengo", "no cuento"]], "fuente": []},  # No está en los documentos: no debe inventar
]


def normalizar(texto):
    """Pasa a minúsculas y quita tildes, para comparar sin problemas ('Cordón' = 'cordon')."""
    texto = unicodedata.normalize("NFD", texto.lower())     # Separa cada letra de su tilde
    return "".join(c for c in texto if unicodedata.category(c) != "Mn")  # Borra las tildes y devuelve el texto limpio


def respuesta_correcta(respuesta, grupos):
    """True si la respuesta tiene al menos una palabra de cada grupo."""
    r = normalizar(respuesta)                               # Respuesta sin tildes y en minúsculas
    return all(any(normalizar(p) in r for p in grupo) for grupo in grupos)  # Cada grupo tiene que tener alguna coincidencia


def recuperacion_correcta(chunks, fuentes):
    """True si al menos un chunk recuperado viene de uno de los archivos esperados."""
    if not fuentes:                                         # Si no hay fuente esperada (pregunta fuera de los documentos)...
        return None                                         # ...no se evalúa
    archivos = [doc.metadata.get("source", "") for doc in chunks]  # Archivos de donde vienen los chunks
    return any(f in a for a in archivos for f in fuentes)   # ¿Alguno coincide con lo esperado?


if __name__ == "__main__":
    nombre = sys.argv[1] if len(sys.argv) > 1 else "pruebas"  # Nombre para el archivo de salida (por defecto "pruebas")
    archivo_salida = f"resultados_{nombre}.csv"             # Ej: resultados_pruebas.csv
    cadena = crear_cadena()                                 # Arma la cadena RAG
    filas = []                                              # Acá se guardan los resultados de cada prueba

    print(f"Evaluando {len(PRUEBAS)} preguntas con K={K}...\n")
    for i, prueba in enumerate(PRUEBAS, start=1):           # Recorre las pruebas numeradas desde 1
        inicio = time.time()                                # Hora de inicio
        try:
            resultado = preguntar(cadena, prueba["pregunta"], [])  # Pregunta SIN historial (cada prueba es independiente)
            respuesta = resultado["answer"]                 # Texto de la respuesta
            chunks = resultado["context"]                   # Chunks que usó
        except Exception as error:                          # Si falló después de los reintentos...
            respuesta, chunks = f"ERROR: {error}", []       # ...lo registra como error
        segundos = time.time() - inicio                     # Tiempo que tardó

        ok_resp = respuesta_correcta(respuesta, prueba["debe_contener"])  # ¿Respuesta correcta?
        ok_rec = recuperacion_correcta(chunks, prueba["fuente"])          # ¿Recuperó del documento correcto?
        archivos = sorted({c.metadata.get("source", "").replace("\\", "/").split("/")[-1] for c in chunks})  # Nombres de archivo recuperados, sin repetir

        print(f"{i:2}. [{'OK' if ok_resp else 'FALLA'}] {prueba['pregunta']} ({segundos:.1f} s)")  # Resumen en la terminal
        filas.append({                                      # Guarda la fila para el CSV
            "n": i,
            "tipo": prueba["tipo"],
            "pregunta": prueba["pregunta"],
            "respuesta": respuesta.replace("\n", " "),      # Respuesta en una sola línea
            "respuesta_correcta": "Sí" if ok_resp else "No",
            "recuperacion_correcta": "-" if ok_rec is None else ("Sí" if ok_rec else "No"),
            "chunks_de": ", ".join(archivos),
            "segundos": round(segundos, 2),
        })
        time.sleep(ESPERA_ENTRE_PREGUNTAS)                  # Pausa para no pasarse del límite del plan gratis

    with open(archivo_salida, "w", newline="", encoding="utf-8-sig") as f:  # utf-8-sig: para que Excel muestre bien las tildes
        escritor = csv.DictWriter(f, fieldnames=filas[0].keys(), delimiter=";")  # Punto y coma: Excel en español lo separa en columnas
        escritor.writeheader()                              # Escribe la fila de títulos
        escritor.writerows(filas)                           # Escribe todas las filas

    # ---------- Resumen final (estos números van al informe) ----------
    total = len(filas)                                      # Cantidad de pruebas
    aciertos = sum(f["respuesta_correcta"] == "Sí" for f in filas)  # Respuestas correctas
    evaluables = [f for f in filas if f["recuperacion_correcta"] != "-"]  # Pruebas donde se evalúa la recuperación
    rec_ok = sum(f["recuperacion_correcta"] == "Sí" for f in evaluables)  # Recuperaciones correctas
    tiempo_prom = sum(f["segundos"] for f in filas) / total # Tiempo promedio

    print("\n========== RESUMEN ==========")
    print(f"Precisión de las respuestas:   {aciertos}/{total} ({aciertos / total:.0%})")
    print(f"Recuperación correcta:         {rec_ok}/{len(evaluables)} ({rec_ok / len(evaluables):.0%})")
    print(f"Tiempo promedio de respuesta:  {tiempo_prom:.1f} s")
    print(f"Resultados guardados en: {archivo_salida}")
