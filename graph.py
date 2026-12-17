"""Grafo del orquestador: topología jerárquica (supervisor + especialistas + síntesis).

    START -> preparar_turno -> supervisor --(arista condicional)--> investigador -> supervisor
                                         |                       -> analista     -> supervisor
                                         +-----------------------> sintetizador -> END

Los especialistas nunca se hablan entre sí: todo pasa por el supervisor (hub and spoke),
que es el único que decide el flujo. Así no hay conflictos de escritura ni pérdida de
contexto: cada aporte queda registrado en el estado compartido con su autor.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Literal

from langchain_core.language_models import BaseChatModel
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import RetryPolicy

import config
from agents.analyst_agent import crear_analista
from agents.common import InyectorFallas, ejecutar_especialista, es_transitorio
from agents.research_agent import crear_investigador
from agents.supervisor import decidir
from agents.synthesizer import sintetizar
from state import EstadoOrquestador, Especialista, invocaciones

log = logging.getLogger("orquestador")


@dataclass
class Modelos:
    """Un modelo por rol. En producción es el mismo; los tests inyectan modelos guionados."""

    supervisor: BaseChatModel
    investigador: BaseChatModel
    analista: BaseChatModel
    sintetizador: BaseChatModel

    @classmethod
    def unico(cls, llm: BaseChatModel) -> "Modelos":
        return cls(llm, llm, llm, llm)


def enrutar(estado: EstadoOrquestador) -> Literal["investigador", "analista", "sintetizador"]:
    """Arista condicional: traduce la decisión del supervisor a un nombre de nodo."""
    match estado.get("siguiente"):
        case "investigador":
            return "investigador"
        case "analista":
            return "analista"
        case _:
            return "sintetizador"


def construir_grafo(
    modelos: Modelos,
    settings: config.Settings,
    checkpointer: BaseCheckpointSaver[Any] | None = None,
    inyector: InyectorFallas | None = None,
) -> CompiledStateGraph:
    inyector = inyector or InyectorFallas(settings.falla_simulada)
    especialistas = {
        "investigador": crear_investigador(modelos.investigador, settings, inyector),
        "analista": crear_analista(modelos.analista, settings, inyector),
    }

    async def preparar_turno(estado: EstadoOrquestador) -> dict[str, Any]:
        """Abre un turno nuevo y reinicia los contadores de control (no borra la memoria)."""
        turno = estado.get("turno", 0) + 1
        log.info("=== Turno %d ===", turno)
        return {"turno": turno, "pasos_supervisor": 0, "siguiente": "FINALIZAR",
                "instruccion_actual": "", "tarea_completa": False}

    async def supervisor(estado: EstadoOrquestador) -> dict[str, Any]:
        decision = await decidir(modelos.supervisor, estado, settings)
        return {
            "decisiones": [decision],
            "siguiente": decision["siguiente"],
            "instruccion_actual": decision["instruccion"],
            "pasos_supervisor": decision["paso"],
        }

    def nodo_especialista(nombre: Especialista):
        async def nodo(estado: EstadoOrquestador) -> dict[str, Any]:
            log.info("[%s] empieza: recibe SOLO la instrucción del supervisor (%d caracteres, sin el historial)",
                     nombre, len(estado["instruccion_actual"]))
            aporte = await ejecutar_especialista(
                especialistas[nombre], nombre, estado["instruccion_actual"], estado["turno"],
                invocaciones(estado, nombre) + 1, settings.recursion_limit_especialista,
            )
            return {"contribuciones": [aporte]}
        nodo.__name__ = nombre
        return nodo

    async def sintetizador(estado: EstadoOrquestador) -> dict[str, Any]:
        respuesta = await sintetizar(modelos.sintetizador, estado)
        return {"messages": [respuesta], "tarea_completa": True, "siguiente": "FINALIZAR"}

    # Reintento a nivel de nodo para fallas transitorias del LLM (429, timeouts) que
    # sobrevivan a los reintentos del propio cliente.
    reintento_llm = RetryPolicy(max_attempts=3, initial_interval=2.0, retry_on=es_transitorio)

    grafo = StateGraph(EstadoOrquestador)
    grafo.add_node("preparar_turno", preparar_turno)
    grafo.add_node("supervisor", supervisor)
    grafo.add_node("investigador", nodo_especialista("investigador"))
    grafo.add_node("analista", nodo_especialista("analista"))
    grafo.add_node("sintetizador", sintetizador, retry_policy=reintento_llm)

    grafo.add_edge(START, "preparar_turno")
    grafo.add_edge("preparar_turno", "supervisor")
    grafo.add_conditional_edges("supervisor", enrutar, ["investigador", "analista", "sintetizador"])
    grafo.add_edge("investigador", "supervisor")
    grafo.add_edge("analista", "supervisor")
    grafo.add_edge("sintetizador", END)
    return grafo.compile(checkpointer=checkpointer, name="orquestador")
