"""Supervisor: el "cerebro" que decide quién interviene y cuándo terminar.

La decisión tiene dos capas:
1. El LLM evalúa el último aporte con una RÚBRICA y elige el siguiente paso
   (salida estructurada con Literal: investigador | analista | FINALIZAR).
2. GUARDAS de código que el LLM no puede saltear (criterio de parada estricto):
   - tope de pasos del supervisor por turno (MAX_PASOS_SUPERVISOR);
   - tope de revisiones por especialista (MAX_REVISIONES_POR_AGENTE);
   - si el LLM falla dos veces al decidir, se pasa a la síntesis con lo que haya.
"""

from __future__ import annotations

import json
import logging
from typing import Literal

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, Field

import config
from state import Contribucion, Decision, EstadoOrquestador, aportes_del_turno, invocaciones

log = logging.getLogger("orquestador")

PROMPT_SUPERVISOR = """Sos el Supervisor de un equipo de análisis de carga de entrenamiento. \
No respondés vos: decidís quién interviene ahora o si es momento de finalizar.

Especialistas disponibles:
- investigador: busca evidencia en una biblioteca de 8 papers de ciencias del deporte \
(session-RPE, monotonía, strain, ACWR, frecuencia cardíaca, HRV, GPS, acelerometría, \
predicción de lesiones). Devuelve hallazgos con citas [paper p.N].
- analista: valida y analiza registros de carga en CSV de la carpeta data/ (calcula \
carga por sesión, carga semanal, monotonía, strain, ACWR y escenarios "qué pasa si").

Reglas de delegación:
- Delegá solo a quien haga falta. Si la pregunta es de evidencia, investigador. Si es de \
cálculo sobre datos, analista. Si pide las dos cosas, primero investigador y después analista.
- Si en un turno anterior ya hay evidencia o cálculos que sirven, reutilizalos: no repitas el trabajo.
- La instrucción para el especialista tiene que ser autocontenida: él NO ve la conversación. \
Incluí todo lo que necesita (ej. nombre exacto del archivo, fecha, factor del escenario, \
qué indicadores buscar).

RÚBRICA para evaluar cada aporte antes de finalizar:
R1 (investigador) Cada afirmación tiene cita de un fragmento recuperado; si no hubo \
evidencia, lo dice en vez de inventar. Chequeo automático: fuentes >= 1 o "sin_evidencia".
R2 (analista) Los números vienen de herramientas (calcular_indicadores o proyectar_semana \
con estado ok) e informa filas excluidas y período analizado.
R3 (cobertura) Cada parte de la pregunta del usuario está cubierta por un aporte con estado "ok".
R4 (coherencia) Si la evidencia y el cálculo usan definiciones distintas (ej. otra fórmula \
de ACWR), devolvé el trabajo al especialista que corresponda con una instrucción correctiva concreta.
Si un aporte no cumple su criterio, devolvelo UNA vez al mismo especialista diciendo qué corregir. \
Si se cumplen R1-R4 (o ya no hay revisiones disponibles), elegí FINALIZAR."""


class DecisionSupervisor(BaseModel):
    """Salida estructurada del supervisor."""

    evaluacion: str = Field(description="Evaluación breve del último aporte con la rúbrica (o 'sin aportes todavía').")
    siguiente: Literal["investigador", "analista", "FINALIZAR"]
    instruccion: str = Field(description="Instrucción autocontenida para el especialista. Vacía si FINALIZAR.")


def _resumen_aporte(c: Contribucion, largo: int) -> dict:
    herramientas = [
        {"herramienta": h["herramienta"], "estado": h["estado"], "intentos": h["intentos"]}
        for h in c["herramientas"]
    ]
    return {
        "id": c["id"], "agente": c["agente"], "estado": c["estado"], "nota": c["nota"],
        "chequeos_automaticos": {
            "fuentes_citables": len(c["fuentes"]),
            "sin_evidencia": any(isinstance(h["resultado"], dict) and h["resultado"].get("sin_evidencia")
                                 for h in c["herramientas"]),
            "calculo_ok": any(h["herramienta"] in ("calcular_indicadores", "proyectar_semana")
                              and h["estado"] == "ok" for h in c["herramientas"]),
            "herramientas": herramientas,
        },
        "resultado": c["resultado"][:largo],
    }


def armar_contexto(estado: EstadoOrquestador, settings: config.Settings) -> str:
    """Contexto ACOTADO del supervisor: pregunta actual, diálogo reciente y aportes resumidos."""
    turno = estado["turno"]
    dialogo = [m for m in estado["messages"] if isinstance(m, (HumanMessage, AIMessage))][-5:]
    previos = aportes_del_turno(estado, turno - 1)
    revisiones_restantes = {
        a: max(0, 1 + settings.max_revisiones_por_agente - invocaciones(estado, a))
        for a in ("investigador", "analista")
    }
    return json.dumps({
        "pregunta_actual": dialogo[-1].text if dialogo else "",
        "dialogo_reciente": [{"rol": "usuario" if isinstance(m, HumanMessage) else "asistente",
                              "texto": m.text[:600]} for m in dialogo[:-1]],
        "aportes_turno_anterior": [_resumen_aporte(c, 400) for c in previos],
        "aportes_este_turno": [_resumen_aporte(c, 2500) for c in aportes_del_turno(estado)],
        "paso": f"{estado['pasos_supervisor'] + 1} de {settings.max_pasos_supervisor}",
        "invocaciones_disponibles": revisiones_restantes,
    }, ensure_ascii=False, indent=1)


async def decidir(llm: BaseChatModel, estado: EstadoOrquestador, settings: config.Settings) -> Decision:
    turno, paso = estado["turno"], estado["pasos_supervisor"] + 1
    forzado: str | None = None

    if paso >= settings.max_pasos_supervisor:
        propuesta = DecisionSupervisor(evaluacion="Tope de pasos alcanzado.", siguiente="FINALIZAR", instruccion="")
        forzado = f"MAX_PASOS_SUPERVISOR ({settings.max_pasos_supervisor}): se fuerza la síntesis"
    else:
        mensajes = [SystemMessage(PROMPT_SUPERVISOR), HumanMessage(armar_contexto(estado, settings))]
        propuesta = None
        for intento in (1, 2):
            try:
                propuesta = await llm.with_structured_output(DecisionSupervisor).ainvoke(mensajes)
                if propuesta is not None:
                    break
            except Exception as error:  # noqa: BLE001
                log.warning("Supervisor: la decisión del LLM falló (intento %d/2): %s", intento, error)
        if propuesta is None:
            propuesta = DecisionSupervisor(evaluacion="No se pudo obtener una decisión válida.",
                                           siguiente="FINALIZAR", instruccion="")
            forzado = "el LLM del supervisor falló 2 veces: se sintetiza con lo disponible"

    siguiente = propuesta.siguiente
    if siguiente != "FINALIZAR":
        maximo = 1 + settings.max_revisiones_por_agente
        if invocaciones(estado, siguiente) >= maximo:
            forzado = f"MAX_REVISIONES_POR_AGENTE: {siguiente} ya intervino {maximo} veces en este turno"
            siguiente = "FINALIZAR"
        elif not propuesta.instruccion.strip():
            forzado = "instrucción vacía para el especialista: se finaliza"
            siguiente = "FINALIZAR"

    return {
        "turno": turno,
        "paso": paso,
        "evaluacion": propuesta.evaluacion,
        "siguiente": siguiente,
        "instruccion": propuesta.instruccion if siguiente != "FINALIZAR" else "",
        "forzado_por": forzado,
    }
