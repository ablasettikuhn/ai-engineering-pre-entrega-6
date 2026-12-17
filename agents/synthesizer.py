"""Sintetizador: fase final que integra los aportes en una sola respuesta para el usuario.

Recibe solo lo necesario (pregunta + aportes del turno y del anterior), no los
mensajes internos de los especialistas.
"""

from __future__ import annotations

import json

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from state import EstadoOrquestador, aportes_del_turno

PROMPT_SINTETIZADOR = """Sos quien redacta la respuesta final para un preparador físico. \
Integrás los aportes de un Investigador (evidencia de papers) y un Analista (cálculos sobre \
el registro del atleta).

Reglas:
- Usá SOLO la información de los aportes. Las citas [paper p.N] se copian tal cual de los \
aportes del Investigador; los números, de los del Analista. No agregues datos propios.
- Interpretá los números a la luz de la evidencia: si la evidencia da un umbral, comparalo; \
si no lo da, decí que la biblioteca no ofrece un umbral para ese indicador.
- Si algún aporte quedó "incompleto" o con "error", o el supervisor tuvo que forzar el cierre, \
decí claramente qué parte no se pudo responder.
- Mencioná las limitaciones relevantes (filas excluidas, advertencias del cálculo, alcance de la evidencia).
- Español, claro y breve (máximo ~250 palabras), con viñetas cuando ayuden. Cerrá con una \
línea "Fuentes:" con los paper_id citados."""


async def sintetizar(llm: BaseChatModel, estado: EstadoOrquestador) -> AIMessage:
    turno = estado["turno"]
    pregunta = next((m.text for m in reversed(estado["messages"]) if isinstance(m, HumanMessage)), "")
    decisiones = [d for d in estado.get("decisiones", []) if d["turno"] == turno]
    contexto = {
        "pregunta": pregunta,
        "aportes_este_turno": [
            {k: c[k] for k in ("agente", "estado", "nota", "resultado", "fuentes")} for c in aportes_del_turno(estado)
        ],
        "aportes_turno_anterior": [
            {k: c[k] for k in ("agente", "estado", "resultado", "fuentes")} for c in aportes_del_turno(estado, turno - 1)
        ],
        "cierre_forzado": next((d["forzado_por"] for d in reversed(decisiones) if d["forzado_por"]), None),
    }
    respuesta = await llm.ainvoke([
        SystemMessage(PROMPT_SINTETIZADOR),
        HumanMessage(json.dumps(contexto, ensure_ascii=False, indent=1)),
    ])
    return AIMessage(content=respuesta.text.strip(), name="sintetizador")
