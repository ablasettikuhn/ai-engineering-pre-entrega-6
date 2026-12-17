"""Exporta el diagrama del grafo (no necesita API keys).

    python exportar_grafo.py

Genera:
- docs/grafo.mmd                  Mermaid del orquestador (el que está en el README)
- docs/grafo_especialista.mmd     Mermaid del ciclo ReAct interno de cada especialista
- docs/grafo.png                  con graph.get_graph().draw_mermaid_png() (usa el servicio
                                  mermaid.ink, así que necesita internet; si falla, quedan los .mmd)
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.outputs import ChatResult

import config
from agents.research_agent import crear_investigador
from graph import Modelos, construir_grafo

DOCS = config.RAIZ / "docs"


class ModeloInerte(BaseChatModel):
    """Solo para dibujar: el grafo se compila pero nunca se ejecuta."""

    @property
    def _llm_type(self) -> str:
        return "inerte"

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> "ModeloInerte":
        return self

    def _generate(self, *args: Any, **kwargs: Any) -> ChatResult:
        raise RuntimeError("ModeloInerte no genera texto")


def main() -> None:
    settings = config.cargar_settings()
    modelo = ModeloInerte()
    grafo = construir_grafo(Modelos.unico(modelo), settings).get_graph()
    especialista = crear_investigador(modelo, settings).get_graph()

    DOCS.mkdir(exist_ok=True)
    (DOCS / "grafo.mmd").write_text(grafo.draw_mermaid(), encoding="utf-8")
    (DOCS / "grafo_especialista.mmd").write_text(especialista.draw_mermaid(), encoding="utf-8")
    print("OK docs/grafo.mmd y docs/grafo_especialista.mmd")
    try:
        (DOCS / "grafo.png").write_bytes(grafo.draw_mermaid_png())
        print("OK docs/grafo.png")
    except Exception as error:  # noqa: BLE001 - sin internet igual quedan los .mmd
        print(f"No se pudo generar el PNG ({type(error).__name__}). El README usa el Mermaid de docs/grafo.mmd.")


if __name__ == "__main__":
    main()
