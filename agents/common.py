"""Piezas compartidas por los especialistas.

1. `ReintentosHerramientas`: middleware que envuelve cada llamada a herramienta.
   - Falla TRANSITORIA (red, timeout, 429, 5xx): reintenta con espera exponencial
     y deja registrado cada intento fallido en el ToolMessage (y en el log).
   - Falla de ARGUMENTOS o de datos (ValueError, archivo inexistente...): NO se
     reintenta a ciegas; el error vuelve al LLM como ToolMessage(status="error")
     para que corrija los argumentos (ciclo ReAct de error -> reintento).
2. `InyectorFallas`: con FALLA_SIMULADA="buscar_evidencia:1" la primera llamada
   lanza un ConnectionError simulado. Sirve para que la traza REAL muestre el
   reintento de forma reproducible (es el mismo camino que toma un 429 real).
3. `ejecutar_especialista`: corre el agente en un hilo AISLADO (solo con su
   instrucción) y convierte su trabajo en una `Contribucion` del estado compartido.
   Si el especialista choca contra su recursion_limit, se conserva lo que alcanzó
   a hacer y la contribución queda "incompleto": las llamadas sin respuesta se
   descartan con su hilo y nunca llegan al hilo persistido del orquestador.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import Awaitable, Callable
from typing import Any

from langchain.agents.middleware import AgentMiddleware, ToolCallRequest
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langgraph.errors import GraphRecursionError
from langgraph.graph.state import CompiledStateGraph

from state import Contribucion, Especialista, LlamadaHerramienta

log = logging.getLogger("herramientas")

NOMBRES_TRANSITORIOS = ("Timeout", "Connection", "ServiceUnavailable", "ResourceExhausted",
                        "TooManyRequests", "ServerError", "InternalServerError", "RateLimit")


class FallaTransitoriaSimulada(ConnectionError):
    """Falla de red inyectada a propósito (FALLA_SIMULADA) para demostrar el reintento."""


def es_transitorio(error: BaseException) -> bool:
    if isinstance(error, (ConnectionError, TimeoutError, asyncio.TimeoutError)):
        return True
    codigo = getattr(error, "status", None) or getattr(error, "status_code", None) or getattr(error, "code", None)
    if isinstance(codigo, int) and (codigo == 429 or codigo >= 500):
        return True
    return any(n in type(error).__name__ for n in NOMBRES_TRANSITORIOS)


class InyectorFallas:
    """Lee FALLA_SIMULADA = "herramienta:n[,otra:m]" y hace fallar las primeras n llamadas."""

    def __init__(self, especificacion: str = "") -> None:
        self.pendientes: dict[str, int] = {}
        for parte in filter(None, (p.strip() for p in especificacion.split(","))):
            nombre, _, veces = parte.partition(":")
            self.pendientes[nombre.strip()] = int(veces or 1)

    def quizas_fallar(self, herramienta: str) -> None:
        if self.pendientes.get(herramienta, 0) > 0:
            self.pendientes[herramienta] -= 1
            raise FallaTransitoriaSimulada(
                f"falla de red simulada en {herramienta} (FALLA_SIMULADA, para demostrar el reintento)"
            )


def _contenido(datos: Any) -> str:
    return json.dumps(datos, ensure_ascii=False, default=str)


class ReintentosHerramientas(AgentMiddleware):
    def __init__(self, agente: str, max_intentos: int = 3, espera_inicial_s: float = 1.0,
                 inyector: InyectorFallas | None = None) -> None:
        super().__init__()
        self.agente = agente
        self.max_intentos = max(1, max_intentos)
        self.espera_inicial_s = espera_inicial_s
        self.inyector = inyector or InyectorFallas()

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Any]],
    ) -> ToolMessage | Any:
        llamada = request.tool_call
        nombre = llamada["name"]
        errores: list[str] = []
        for intento in range(1, self.max_intentos + 1):
            try:
                self.inyector.quizas_fallar(nombre)
                resultado = await handler(request)
            except Exception as error:  # noqa: BLE001 - se clasifica abajo
                descripcion = f"{type(error).__name__}: {error}"
                if not es_transitorio(error):
                    # Error de argumentos/datos: vuelve al LLM para que lo corrija.
                    log.info("    [%s] %s -> error de argumentos: %s", self.agente, nombre, descripcion)
                    return ToolMessage(
                        content=_contenido({"error": descripcion,
                                            "sugerencia": "Revisá los argumentos y volvé a llamar a la herramienta."}),
                        tool_call_id=llamada["id"], name=nombre, status="error",
                        response_metadata={"intentos": intento, "errores_previos": errores},
                    )
                errores.append(f"intento {intento}: {descripcion}")
                if intento == self.max_intentos:
                    log.warning("    [%s] %s -> falló %d veces, se informa el error al agente",
                                self.agente, nombre, intento)
                    return ToolMessage(
                        content=_contenido({"error": f"La herramienta falló {intento} veces seguidas: {descripcion}"}),
                        tool_call_id=llamada["id"], name=nombre, status="error",
                        response_metadata={"intentos": intento, "errores_previos": errores},
                    )
                espera = self.espera_inicial_s * 2 ** (intento - 1)
                log.warning("    [%s] %s -> intento %d/%d falló (%s). Reintento en %.1f s",
                            self.agente, nombre, intento, self.max_intentos, descripcion, espera)
                await asyncio.sleep(espera)
                continue
            if errores:
                log.info("    [%s] %s -> OK en el intento %d (tras %d falla/s)",
                         self.agente, nombre, intento, len(errores))
            if isinstance(resultado, ToolMessage):
                resultado.response_metadata = {
                    **(resultado.response_metadata or {}), "intentos": intento, "errores_previos": errores,
                }
            return resultado
        raise AssertionError("inalcanzable")


def _leer_json(texto: str) -> Any:
    try:
        return json.loads(texto)
    except (json.JSONDecodeError, TypeError):
        return texto


def extraer_llamadas(mensajes: list[BaseMessage]) -> list[LlamadaHerramienta]:
    """Empareja cada tool_call con su ToolMessage (o la marca 'sin_respuesta' si el ciclo se cortó)."""
    respuestas = {m.tool_call_id: m for m in mensajes if isinstance(m, ToolMessage)}
    llamadas: list[LlamadaHerramienta] = []
    for m in mensajes:
        if not isinstance(m, AIMessage):
            continue
        for tc in m.tool_calls:
            r = respuestas.get(tc["id"])
            meta = (r.response_metadata or {}) if r else {}
            llamadas.append({
                "herramienta": tc["name"],
                "args": tc["args"],
                "estado": "sin_respuesta" if r is None else ("error" if r.status == "error" else "ok"),
                "intentos": int(meta.get("intentos", 1 if r else 0)),
                "errores_previos": list(meta.get("errores_previos", [])),
                "resultado": _leer_json(r.text) if r else None,
            })
    return llamadas


def _fuentes(llamadas: list[LlamadaHerramienta]) -> list[str]:
    citas: list[str] = []
    for ll in llamadas:
        res = ll["resultado"]
        if ll["estado"] == "ok" and isinstance(res, dict):
            for frag in res.get("fragmentos", []):
                if frag.get("cita") and frag["cita"] not in citas:
                    citas.append(frag["cita"])
    return citas


async def ejecutar_especialista(
    agente: CompiledStateGraph,
    nombre: Especialista,
    instruccion: str,
    turno: int,
    numero: int,
    recursion_limit: int,
) -> Contribucion:
    """Corre el especialista en su propio hilo y devuelve su aporte estructurado."""
    inicio = time.perf_counter()
    ultimo: dict[str, Any] = {"messages": [HumanMessage(instruccion)]}
    estado, nota = "ok", None
    try:
        async for valores in agente.astream(
            {"messages": [HumanMessage(instruccion)]},
            {"recursion_limit": recursion_limit},
            stream_mode="values",
        ):
            ultimo = valores
    except GraphRecursionError:
        estado = "incompleto"
        nota = (f"El especialista alcanzó su recursion_limit ({recursion_limit}). Se conserva lo que "
                "alcanzó a hacer; las llamadas sin respuesta quedaron en su hilo aislado.")
    except Exception as error:  # noqa: BLE001 - un especialista caído no tumba al orquestador
        estado = "error"
        nota = f"{type(error).__name__}: {str(error)[:300]}"

    mensajes: list[BaseMessage] = list(ultimo.get("messages", []))
    llamadas = extraer_llamadas(mensajes)
    final = next((m for m in reversed(mensajes) if isinstance(m, AIMessage) and not m.tool_calls), None)
    resultado = final.text.strip() if final else ""
    if estado == "ok" and not resultado:
        estado, nota = "incompleto", "El especialista no devolvió un texto final."
    return {
        "id": f"t{turno}-{nombre}-{numero}",
        "turno": turno,
        "agente": nombre,
        "instruccion": instruccion,
        "resultado": resultado,
        "herramientas": llamadas,
        "fuentes": _fuentes(llamadas),
        "estado": estado,
        "nota": nota,
        "duracion_s": round(time.perf_counter() - inicio, 2),
    }
