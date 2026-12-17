"""Estado compartido del orquestador (esquema de datos que ven todos los nodos).

Diseño:
- `messages` (heredado de MessagesState) guarda SOLO el diálogo con el usuario:
  sus preguntas y las respuestas finales del sintetizador. Los mensajes internos
  de cada especialista (tool calls, resultados) viven en un hilo aislado y nunca
  se mezclan acá: así el historial no se contamina y nunca queda una llamada a
  herramienta sin respuesta en el hilo persistido.
- `contribuciones` registra QUÉ agente aportó QUÉ, en qué turno, con qué
  herramientas y fuentes. Su reducer (operator.add) solo agrega: ningún agente
  puede pisar el aporte de otro.
- `decisiones` es la bitácora del supervisor (a quién delegó, por qué y si una
  guarda de código lo forzó).
- `turno`, `pasos_supervisor`, `siguiente`, `instruccion_actual` y
  `tarea_completa` son los campos de control del flujo. `siguiente` y
  `tarea_completa` cumplen el papel de `next_agent` y `task_completed`
  que sugiere la consigna.
"""

from __future__ import annotations

import operator
from typing import Annotated, Any, Literal, TypedDict

from langgraph.graph import MessagesState

Especialista = Literal["investigador", "analista"]
Destino = Literal["investigador", "analista", "FINALIZAR"]
EstadoAporte = Literal["ok", "incompleto", "error"]


class LlamadaHerramienta(TypedDict):
    herramienta: str
    args: dict[str, Any]
    estado: Literal["ok", "error", "sin_respuesta"]
    intentos: int
    errores_previos: list[str]
    resultado: Any


class Contribucion(TypedDict):
    id: str  # ej. "t1-investigador-1"
    turno: int
    agente: Especialista
    instruccion: str  # lo ÚNICO que recibió el especialista (sin el historial del sistema)
    resultado: str  # texto final del especialista
    herramientas: list[LlamadaHerramienta]
    fuentes: list[str]  # citas que devolvieron las herramientas: "haddad-2017 p.4"
    estado: EstadoAporte
    nota: str | None
    duracion_s: float


class Decision(TypedDict):
    turno: int
    paso: int
    evaluacion: str  # evaluación del último aporte con la rúbrica
    siguiente: Destino
    instruccion: str
    forzado_por: str | None  # guarda de código que cambió la decisión del LLM


class EstadoOrquestador(MessagesState):
    turno: int
    pasos_supervisor: int
    siguiente: Destino
    instruccion_actual: str
    tarea_completa: bool
    contribuciones: Annotated[list[Contribucion], operator.add]
    decisiones: Annotated[list[Decision], operator.add]


def aportes_del_turno(estado: EstadoOrquestador, turno: int | None = None) -> list[Contribucion]:
    turno = estado.get("turno", 0) if turno is None else turno
    return [c for c in estado.get("contribuciones", []) if c["turno"] == turno]


def invocaciones(estado: EstadoOrquestador, agente: Especialista) -> int:
    return sum(1 for c in aportes_del_turno(estado) if c["agente"] == agente)
