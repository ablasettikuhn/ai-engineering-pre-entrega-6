"""Chequea, antes de la demo, que todo esté listo (usa 1 llamada al LLM y 1 búsqueda).

    python verificar_entorno.py
"""

from __future__ import annotations

import os
import sys

import config
from tools import cargas, evidencia


def paso(nombre: str, funcion) -> bool:
    try:
        detalle = funcion()
        print(f"[OK]    {nombre}: {detalle}")
        return True
    except Exception as error:  # noqa: BLE001
        print(f"[FALLA] {nombre}: {type(error).__name__}: {error}")
        return False


def main() -> None:
    config.configurar_logging()
    settings = config.cargar_settings()

    def claves() -> str:
        faltan = [c for c in ("GOOGLE_API_KEY", "PINECONE_API_KEY") if not os.getenv(c, "").strip()]
        if faltan:
            raise RuntimeError(f"faltan en .env: {faltan}")
        return "GOOGLE_API_KEY y PINECONE_API_KEY presentes"

    def pinecone() -> str:
        buscador = evidencia.BuscadorPinecone(settings)
        n = buscador.vectores_en_namespace()
        if n == 0:
            raise RuntimeError(f"el namespace '{settings.pinecone_namespace}' está vacío: corré la ingesta de la Pre-entrega 4")
        evidencia.usar_buscador(buscador)
        return f"índice '{settings.index_name}', namespace '{settings.pinecone_namespace}' con {n} vectores"

    def busqueda() -> str:
        r = evidencia.buscar("session-RPE training monotony and strain", 3, settings)
        if r["sin_evidencia"]:
            raise RuntimeError(f"ningún fragmento superó el umbral (mejor similitud {r['mejor_similitud']})")
        return f"{len(r['fragmentos'])} fragmento(s); el mejor: {r['fragmentos'][0]['cita']} ({r['fragmentos'][0]['similitud']})"

    def llm() -> str:
        respuesta = config.crear_llm(settings).invoke("Respondé solo con la palabra: listo")
        return f"{settings.llm_provider}:{settings.llm_model} respondió '{respuesta.text.strip()[:40]}'"

    def datos() -> str:
        r = cargas.validar("cargas_j07.csv")
        return f"{r['filas_validas']}/{r['filas_totales']} filas válidas (la inválida es a propósito: rpe 30)"

    resultados = [paso("Claves", claves), paso("Datos del atleta", datos)]
    if resultados[0]:
        resultados += [paso("Pinecone", pinecone), paso("Búsqueda de prueba", busqueda), paso("LLM", llm)]
    print("\nTodo listo para la demo." if all(resultados) else "\nHay algo para corregir antes de la demo.")
    sys.exit(0 if all(resultados) else 1)


if __name__ == "__main__":
    main()
