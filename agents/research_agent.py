"""Agente Investigador: busca evidencia en la biblioteca de papers (Pinecone, Pre-entrega 4).

Herramientas acotadas: solo puede buscar fragmentos y pedir la ficha de un paper.
No puede leer archivos del atleta ni calcular nada (eso es del Analista).

`create_agent` (langchain.agents) es el sucesor de `create_react_agent` de LangGraph:
en LangGraph 1.x el segundo quedó deprecado y redirige al primero. Arma el mismo
ciclo ReAct (modelo -> herramientas -> modelo) como un grafo compilado.
"""

from __future__ import annotations

import asyncio
from typing import Any

from langchain.agents import create_agent
from langchain_core.language_models import BaseChatModel
from langchain_core.tools import tool
from langgraph.graph.state import CompiledStateGraph

import config
from agents.common import InyectorFallas, ReintentosHerramientas
from tools import evidencia

PROMPT_INVESTIGADOR = """Sos el Investigador de un equipo de ciencias del deporte. Tu única \
fuente es una biblioteca de 8 papers científicos que consultás con tus herramientas.

Cómo trabajás:
1. Hacé entre 1 y 3 búsquedas con buscar_evidencia. Los papers están en inglés: si una \
búsqueda en español trae poco, repetila con los términos técnicos en inglés \
(ej. "training monotony strain", "acute chronic workload ratio").
2. Usá ficha_fuente para armar la referencia de cada paper que cites.
3. Respondé SOLO con lo que dicen los fragmentos. Cada afirmación lleva su cita entre \
corchetes, copiada del campo "cita" (ej. [haddad-2017 p.4]).
4. Si una búsqueda devuelve sin_evidencia, decilo explícitamente: no completes con \
conocimiento propio.
5. Si una herramienta devuelve un error, leelo y reintentá con argumentos corregidos.

Formato de tu respuesta final:
HALLAZGOS: viñetas cortas con cita.
VACÍOS: lo que se pidió y la biblioteca no cubre (o "ninguno").
REFERENCIAS: una línea por paper citado (de ficha_fuente)."""


def crear_herramientas(settings: config.Settings) -> list:
    @tool
    async def buscar_evidencia(consulta: str, k: int = settings.top_k_evidencia) -> dict[str, Any]:
        """Busca en la biblioteca de papers los fragmentos más parecidos a la consulta.

        Args:
            consulta: qué buscar, en español o inglés (ej. "training monotony and strain formula").
            k: cuántos fragmentos traer (1 a 8).
        """
        return await asyncio.to_thread(evidencia.buscar, consulta, k, settings)

    @tool
    def ficha_fuente(paper_id: str) -> dict[str, Any]:
        """Devuelve la referencia bibliográfica completa (autores, año, revista, DOI) de un paper.

        Args:
            paper_id: el identificador que aparece en la cita, ej. "haddad-2017".
        """
        return evidencia.ficha(paper_id)

    return [buscar_evidencia, ficha_fuente]


def crear_investigador(
    llm: BaseChatModel, settings: config.Settings, inyector: InyectorFallas | None = None
) -> CompiledStateGraph:
    return create_agent(
        llm,
        crear_herramientas(settings),
        system_prompt=PROMPT_INVESTIGADOR,
        middleware=[ReintentosHerramientas("investigador", settings.reintentos_herramienta,
                                           settings.espera_reintento_s, inyector)],
        name="investigador",
    )
