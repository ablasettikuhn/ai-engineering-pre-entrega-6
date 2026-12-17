"""Ejecución de turnos con traza, persistencia y reparación del hilo.

- `abrir_orquestador`: grafo + AsyncSqliteSaver. Cada thread_id es una conversación
  que sobrevive aunque el proceso termine (memoria entre reinicios).
- `ejecutar_turno`: manda un mensaje, registra en la traza cada decisión del
  supervisor, cada herramienta (con sus reintentos) y la respuesta final.
- `reparar_hilo`: si el grafo se corta por recursion_limit, deja el hilo
  consistente para el turno siguiente (corrección de la Pre-entrega 5).
"""

from __future__ import annotations

import json
import logging
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.errors import GraphRecursionError
from langgraph.graph.state import CompiledStateGraph

import config
from agents.common import InyectorFallas
from graph import Modelos, construir_grafo
from state import Contribucion, Decision

log = logging.getLogger("orquestador")


@asynccontextmanager
async def abrir_orquestador(
    settings: config.Settings, modelos: Modelos | None = None, inyector: InyectorFallas | None = None
) -> AsyncIterator[CompiledStateGraph]:
    settings.checkpoint_db.parent.mkdir(parents=True, exist_ok=True)
    async with AsyncSqliteSaver.from_conn_string(str(settings.checkpoint_db)) as checkpointer:
        yield construir_grafo(modelos or Modelos.unico(config.crear_llm(settings)), settings, checkpointer, inyector)


# ---------------------------------------------------------------------------
# Traza
# ---------------------------------------------------------------------------
@dataclass
class TurnoTraza:
    thread_id: str
    usuario: str
    pid: int = field(default_factory=os.getpid)
    inicio: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))
    memoria_previa: dict[str, Any] = field(default_factory=dict)
    eventos: list[dict[str, Any]] = field(default_factory=list)
    respuesta: str = ""
    error: str | None = None
    reparacion: dict[str, Any] | None = None

    def a_dict(self) -> dict[str, Any]:
        return asdict(self)


def _corto(valor: Any, largo: int = 220) -> str:
    texto = valor if isinstance(valor, str) else json.dumps(valor, ensure_ascii=False, default=str)
    texto = " ".join(texto.split())
    return texto if len(texto) <= largo else texto[: largo - 3] + "..."


def _registrar_decision(t: TurnoTraza, d: Decision) -> None:
    t.eventos.append({"tipo": "decision_supervisor", **d})
    log.info("[supervisor] paso %d -> %s", d["paso"], d["siguiente"])
    log.info("    evaluación: %s", _corto(d["evaluacion"], 300))
    if d["instruccion"]:
        log.info("    instrucción: %s", _corto(d["instruccion"], 300))
    if d["forzado_por"]:
        log.info("    GUARDA: %s", d["forzado_por"])


def _registrar_aporte(t: TurnoTraza, c: Contribucion) -> None:
    t.eventos.append({"tipo": "aporte", **c})
    log.info("[%s] terminó. Herramientas usadas:", c["agente"])
    for h in c["herramientas"]:
        for error in h["errores_previos"]:
            log.info("    ! %s %s -> REINTENTO", h["herramienta"], error)
        intentos = f" (intento {h['intentos']})" if h["intentos"] > 1 else ""
        log.info("    -> %s(%s) = %s%s", h["herramienta"], _corto(h["args"], 120), h["estado"], intentos)
        log.info("       %s", _corto(h["resultado"]))
    log.info("    estado del aporte: %s | fuentes: %s | %.1f s", c["estado"], c["fuentes"] or "-", c["duracion_s"])
    if c["nota"]:
        log.info("    nota: %s", c["nota"])
    log.info("    resultado: %s", _corto(c["resultado"], 400))


async def resumen_memoria(app: CompiledStateGraph, thread_id: str) -> dict[str, Any]:
    estado = await app.aget_state({"configurable": {"thread_id": thread_id}})
    v = estado.values or {}
    return {
        "checkpoint_encontrado": bool(v),
        "mensajes": len(v.get("messages", [])),
        "contribuciones": len(v.get("contribuciones", [])),
        "ultimo_turno": v.get("turno", 0),
        "nodos_pendientes": list(estado.next),
    }


async def ejecutar_turno(
    app: CompiledStateGraph, mensaje: str, thread_id: str, recursion_limit: int
) -> TurnoTraza:
    t = TurnoTraza(thread_id=thread_id, usuario=mensaje)
    config_hilo = {"configurable": {"thread_id": thread_id}, "recursion_limit": recursion_limit}
    t.memoria_previa = await resumen_memoria(app, thread_id)
    log.info("[thread=%s | pid=%d] Usuario: %s", thread_id, t.pid, mensaje)
    if t.memoria_previa["checkpoint_encontrado"]:
        log.info("    memoria: checkpoint con %d mensajes y %d aportes (último turno %d)",
                 t.memoria_previa["mensajes"], t.memoria_previa["contribuciones"], t.memoria_previa["ultimo_turno"])

    try:
        async for evento in app.astream({"messages": [HumanMessage(mensaje)]}, config_hilo, stream_mode="updates"):
            for nodo, cambios in evento.items():
                if not cambios:
                    continue
                for d in cambios.get("decisiones", []):
                    _registrar_decision(t, d)
                for c in cambios.get("contribuciones", []):
                    _registrar_aporte(t, c)
                if nodo == "sintetizador":
                    t.respuesta = cambios["messages"][-1].text
                    t.eventos.append({"tipo": "respuesta_final", "texto": t.respuesta})
                    log.info("[sintetizador] respuesta final:\n%s", t.respuesta)
    except GraphRecursionError:
        t.error = f"Se alcanzó el recursion_limit ({recursion_limit}) y LangGraph cortó la ejecución."
        log.warning("CORTE: %s", t.error)
        t.reparacion = await reparar_hilo(app, thread_id)
        t.eventos.append({"tipo": "reparacion_hilo", **t.reparacion})
    return t


# ---------------------------------------------------------------------------
# Reparación del hilo tras un corte por recursion_limit
# ---------------------------------------------------------------------------
def _llamadas_huerfanas(mensajes: list[BaseMessage]) -> list[tuple[AIMessage, list[dict[str, Any]]]]:
    respondidas = {m.tool_call_id for m in mensajes if isinstance(m, ToolMessage)}
    huerfanas = []
    for m in mensajes:
        if isinstance(m, AIMessage) and m.tool_calls:
            sin_respuesta = [tc for tc in m.tool_calls if tc["id"] not in respondidas]
            if sin_respuesta:
                huerfanas.append((m, sin_respuesta))
    return huerfanas


async def reparar_hilo(app: CompiledStateGraph, thread_id: str) -> dict[str, Any]:
    """Deja el hilo listo para el próximo turno.

    1. Llamadas a herramientas sin respuesta: el AIMessage que las pidió se reemplaza
       (mismo id, así add_messages lo sustituye en su lugar) por una versión sin esas
       tool_calls y con una nota. Ningún proveedor acepta un tool_call sin su resultado.
    2. Nodos pendientes: la actualización se registra "como si" la hubiera hecho el
       sintetizador (as_node), así el próximo paso es END y no queda nada colgado.
    3. Se agrega un aviso al usuario y se limpian los campos de control.
    """
    cfg = {"configurable": {"thread_id": thread_id}}
    antes = await app.aget_state(cfg)
    mensajes = list(antes.values.get("messages", []))
    reemplazos: list[BaseMessage] = []
    canceladas: list[str] = []
    for mensaje, sin_respuesta in _llamadas_huerfanas(mensajes):
        ids = {tc["id"] for tc in sin_respuesta}
        canceladas += [tc["name"] for tc in sin_respuesta]
        nota = f"[llamadas canceladas por recursion_limit: {', '.join(tc['name'] for tc in sin_respuesta)}]"
        reemplazos.append(AIMessage(
            id=mensaje.id, name=mensaje.name,
            content=f"{mensaje.text}\n{nota}".strip(),
            tool_calls=[tc for tc in mensaje.tool_calls if tc["id"] not in ids],
        ))
    turno = antes.values.get("turno", 0)
    aportes = [c["id"] for c in antes.values.get("contribuciones", []) if c["turno"] == turno]
    aviso = AIMessage(
        name="sistema",
        content=("No pude terminar la respuesta: la ejecución se cortó por el límite de pasos "
                 f"(recursion_limit). Quedaron guardados estos aportes: {aportes or 'ninguno'}. "
                 "Pedime que continúe y retomo desde ahí."),
    )
    await app.aupdate_state(
        cfg,
        {"messages": [*reemplazos, aviso], "siguiente": "FINALIZAR", "instruccion_actual": "",
         "tarea_completa": False},
        as_node="sintetizador",
    )
    despues = await app.aget_state(cfg)
    reporte = {
        "nodos_pendientes_antes": list(antes.next),
        "nodos_pendientes_despues": list(despues.next),
        "llamadas_huerfanas_canceladas": canceladas,
        "aportes_conservados": aportes,
        "hilo_consistente": not despues.next and not _llamadas_huerfanas(list(despues.values["messages"])),
    }
    log.info("REPARACIÓN DEL HILO: pendientes %s -> %s | llamadas huérfanas canceladas: %s | aportes conservados: %s",
             reporte["nodos_pendientes_antes"], reporte["nodos_pendientes_despues"],
             canceladas or "ninguna", aportes or "ninguno")
    return reporte


def guardar_traza(nombre: str, datos: dict[str, Any]) -> None:
    config.TRAZAS_DIR.mkdir(parents=True, exist_ok=True)
    (config.TRAZAS_DIR / f"{nombre}.json").write_text(
        json.dumps(datos, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )
