"""Backend del Investigador: búsqueda semántica en el índice Pinecone de la Pre-entrega 4.

Se reutiliza el índice tal como quedó (mismo modelo de embeddings, misma dimensión,
mismo namespace y misma metadata). No se vuelve a indexar nada.

El backend es intercambiable (protocolo `Buscador`): los tests usan uno en memoria,
así se prueba el orquestador sin gastar cuota de Pinecone ni de Gemini.
"""

from __future__ import annotations

import json
import os
from functools import lru_cache
from typing import Any, Protocol

import config

LARGO_FRAGMENTO = 900  # caracteres del chunk que ve el Investigador (contexto acotado)


class Buscador(Protocol):
    def buscar(self, consulta: str, k: int) -> list[dict[str, Any]]:
        """Devuelve [{id, score, metadata}] ordenados por similitud coseno."""
        ...


class BuscadorPinecone:
    """Búsqueda vectorial con el SDK nativo de Pinecone (igual que en la Pre-entrega 4)."""

    def __init__(self, settings: config.Settings) -> None:
        from langchain_google_genai import GoogleGenerativeAIEmbeddings
        from pinecone import Pinecone

        clave = os.getenv("PINECONE_API_KEY", "").strip()
        if not clave:
            raise RuntimeError("Falta PINECONE_API_KEY en el .env (la misma de la Pre-entrega 4).")
        pc = Pinecone(api_key=clave)
        if not pc.has_index(settings.index_name):
            raise RuntimeError(
                f"El índice '{settings.index_name}' no existe en tu cuenta de Pinecone. "
                "Volvé a correr la ingesta de la Pre-entrega 4 (python setup_pinecone.py y python ingesta.py)."
            )
        self._indice = pc.Index(host=pc.describe_index(settings.index_name).host)
        self._namespace = settings.pinecone_namespace
        self._embeddings = GoogleGenerativeAIEmbeddings(
            model=settings.embeddings_model,
            output_dimensionality=settings.embeddings_dim,
        )

    def buscar(self, consulta: str, k: int) -> list[dict[str, Any]]:
        respuesta = self._indice.query(
            vector=self._embeddings.embed_query(consulta),
            top_k=k,
            namespace=self._namespace,
            include_metadata=True,
        )
        return [{"id": m.id, "score": float(m.score), "metadata": dict(m.metadata or {})} for m in respuesta.matches]

    def vectores_en_namespace(self) -> int:
        resumen = self._indice.describe_index_stats().namespaces.get(self._namespace)
        return resumen.vector_count if resumen else 0


_buscador: Buscador | None = None


def usar_buscador(buscador: Buscador | None) -> None:
    """Inyecta el backend (los tests pasan uno en memoria; None vuelve a Pinecone)."""
    global _buscador
    _buscador = buscador


def buscador_actual(settings: config.Settings) -> Buscador:
    global _buscador
    if _buscador is None:
        _buscador = BuscadorPinecone(settings)
    return _buscador


def cita(metadata: dict[str, Any]) -> str:
    pagina, fin = metadata.get("pagina"), metadata.get("pagina_fin")
    paginas = f"p.{int(pagina)}" if pagina is not None else "p.?"
    if fin is not None and pagina is not None and int(fin) != int(pagina):
        paginas = f"pp.{int(pagina)}-{int(fin)}"
    return f"{metadata.get('doc_id', '?')} {paginas}"


def buscar(consulta: str, k: int, settings: config.Settings) -> dict[str, Any]:
    """Aplica el umbral calibrado en la Pre-entrega 4: debajo de él no hay evidencia."""
    k = max(1, min(int(k), 8))
    resultados = buscador_actual(settings).buscar(consulta, k)
    relevantes = [r for r in resultados if r["score"] >= settings.umbral_similitud]
    mejor = round(max((r["score"] for r in resultados), default=0.0), 3)
    if not relevantes:
        return {
            "consulta": consulta,
            "sin_evidencia": True,
            "mejor_similitud": mejor,
            "umbral": settings.umbral_similitud,
            "mensaje": "Ningún fragmento supera el umbral: la biblioteca no tiene evidencia sobre esto.",
        }
    return {
        "consulta": consulta,
        "sin_evidencia": False,
        "umbral": settings.umbral_similitud,
        "fragmentos": [
            {
                "cita": cita(r["metadata"]),
                "paper_id": r["metadata"].get("doc_id"),
                "similitud": round(r["score"], 3),
                "texto": str(r["metadata"].get("texto", ""))[:LARGO_FRAGMENTO],
            }
            for r in relevantes
        ],
        "descartados_bajo_umbral": len(resultados) - len(relevantes),
    }


@lru_cache(maxsize=1)
def _fuentes() -> dict[str, dict[str, Any]]:
    return {f["id"]: f for f in json.loads(config.FUENTES.read_text(encoding="utf-8"))}


def ficha(paper_id: str) -> dict[str, Any]:
    fuentes = _fuentes()
    if paper_id not in fuentes:
        raise ValueError(f"paper_id desconocido: '{paper_id}'. Válidos: {sorted(fuentes)}")
    f = fuentes[paper_id]
    return {
        "paper_id": paper_id,
        "referencia": f"{f['autores']} ({f['anio']}). {f['titulo']}. {f['revista']}.",
        "doi": f"https://doi.org/{f['doi']}",
        "licencia": f["licencia"],
    }
