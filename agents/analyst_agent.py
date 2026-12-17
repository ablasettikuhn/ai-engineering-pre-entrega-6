"""Agente Analista: valida el registro de cargas del atleta y calcula indicadores.

Herramientas acotadas: validar el esquema del CSV, calcular indicadores y proyectar
un escenario. No puede buscar en la biblioteca (eso es del Investigador) y todo
número que reporta sale de una herramienta, nunca de "cuentas de cabeza" del LLM.
"""

from __future__ import annotations

from typing import Any

from langchain.agents import create_agent
from langchain_core.language_models import BaseChatModel
from langchain_core.tools import tool
from langgraph.graph.state import CompiledStateGraph

import config
from agents.common import InyectorFallas, ReintentosHerramientas
from tools import cargas

PROMPT_ANALISTA = """Sos el Analista de datos de carga de entrenamiento. Trabajás con \
registros diarios en CSV de la carpeta data/ (columnas: fecha, sesion, rpe, minutos).

Cómo trabajás:
1. Siempre empezá con validar_registro para conocer filas inválidas, duplicadas o \
días sin registro.
2. Calculá con calcular_indicadores (o proyectar_semana si te piden un escenario). \
NUNCA hagas cuentas por tu cuenta: todo número sale de una herramienta.
3. Si una herramienta devuelve un error, leelo, corregí los argumentos y reintentá una vez.
4. No interpretes riesgo de lesión ni des recomendaciones clínicas: reportá los números, \
las fórmulas usadas y las limitaciones de los datos. La interpretación la hace otro agente.

Formato de tu respuesta final:
DATOS: archivo, período analizado, filas excluidas (con el motivo) y días sin registro.
RESULTADOS: por semana carga total (UA), monotonía y strain; luego carga aguda, crónica, \
ACWR (promedios móviles) y ACWR EWMA. Si hubo proyección, actual vs. proyectado.
FÓRMULAS: las que devolvió la herramienta.
ADVERTENCIAS: las que devolvió la herramienta."""


def crear_herramientas() -> list:
    @tool
    def validar_registro(archivo: str) -> dict[str, Any]:
        """Valida cada fila del CSV contra el esquema (fecha ISO, rpe 0-10, minutos 0-300, sin fechas duplicadas).

        Args:
            archivo: nombre del CSV dentro de data/, ej. "cargas_j07.csv".
        """
        return cargas.validar(archivo)

    @tool
    def calcular_indicadores(archivo: str, fecha_fin: str | None = None) -> dict[str, Any]:
        """Calcula carga por sesión (session-RPE), carga semanal, monotonía, strain y ACWR de los 28 días que terminan en fecha_fin.

        Args:
            archivo: nombre del CSV dentro de data/.
            fecha_fin: último día del período en formato AAAA-MM-DD (por defecto, la última fecha del registro).
        """
        return cargas.calcular(archivo, fecha_fin)

    @tool
    def proyectar_semana(archivo: str, factor: float, fecha_fin: str | None = None) -> dict[str, Any]:
        """Escenario: supone que la semana siguiente repite la última semana multiplicada por factor y recalcula los indicadores.

        Args:
            archivo: nombre del CSV dentro de data/.
            factor: multiplicador de la carga (0.7 = bajar 30 %, 1.2 = subir 20 %). Entre 0 y 3.
            fecha_fin: último día real del registro (AAAA-MM-DD); por defecto, la última fecha.
        """
        return cargas.proyectar(archivo, factor, fecha_fin)

    return [validar_registro, calcular_indicadores, proyectar_semana]


def crear_analista(
    llm: BaseChatModel, settings: config.Settings, inyector: InyectorFallas | None = None
) -> CompiledStateGraph:
    return create_agent(
        llm,
        crear_herramientas(),
        system_prompt=PROMPT_ANALISTA,
        middleware=[ReintentosHerramientas("analista", settings.reintentos_herramienta,
                                           settings.espera_reintento_s, inyector)],
        name="analista",
    )
