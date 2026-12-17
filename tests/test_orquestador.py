"""Pruebas SIN API keys: modelos "guionados" y una biblioteca en memoria en vez de Pinecone.

Verifican la arquitectura: delegación jerárquica, estado compartido con autoría, reintento
tras error, memoria al reabrir la base, condiciones de parada, corte por recursion_limit con
reparación del hilo y aislamiento del contexto de los especialistas.

    python -m pytest -q
"""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableLambda

import config
from agents.common import InyectorFallas
from agents.supervisor import DecisionSupervisor
from graph import Modelos
from runner import abrir_orquestador, ejecutar_turno, reparar_hilo
from tools import cargas, evidencia


# ---------------------------------------------------------------------------
# Dobles de prueba
# ---------------------------------------------------------------------------
class ModeloGuionado(BaseChatModel):
    """Devuelve respuestas predefinidas y guarda lo que recibió en cada llamada."""

    respuestas: list[AIMessage] = []
    decisiones: list[DecisionSupervisor] = []
    recibido: list[list[BaseMessage]] = []
    repetir: bool = False

    @property
    def _llm_type(self) -> str:
        return "guionado"

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> "ModeloGuionado":
        return self

    def with_structured_output(self, schema: Any, **kwargs: Any):  # type: ignore[override]
        async def decidir(mensajes: list[BaseMessage]) -> DecisionSupervisor:
            self.recibido.append(list(mensajes))
            return self.decisiones[0] if self.repetir else self.decisiones.pop(0)
        return RunnableLambda(decidir)

    def _generate(self, messages: list[BaseMessage], stop: Any = None, run_manager: Any = None,
                  **kwargs: Any) -> ChatResult:
        self.recibido.append(list(messages))
        if self.repetir:
            n = len(self.recibido)
            base = self.respuestas[0]
            respuesta = AIMessage(content=base.content, id=f"r-{n}",
                                  tool_calls=[{**tc, "id": f"{tc['id']}-{n}"} for tc in base.tool_calls])
        else:
            respuesta = self.respuestas.pop(0)
        return ChatResult(generations=[ChatGeneration(message=respuesta)])


def llamada(nombre: str, args: dict[str, Any], id_: str) -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": nombre, "args": args, "id": id_}])


def decision(siguiente: str, instruccion: str = "", evaluacion: str = "ok") -> DecisionSupervisor:
    return DecisionSupervisor(evaluacion=evaluacion, siguiente=siguiente, instruccion=instruccion)


class BibliotecaEnMemoria:
    def __init__(self, score: float = 0.82) -> None:
        self.score = score
        self.consultas: list[str] = []

    def buscar(self, consulta: str, k: int) -> list[dict[str, Any]]:
        self.consultas.append(consulta)
        return [{"id": "haddad-2017-c010", "score": self.score, "metadata": {
            "doc_id": "haddad-2017", "pagina": 4, "pagina_fin": 4,
            "texto": "Monotony = weekly mean TL/SD ... Training strain = Weekly TL x monotony"}}]


INSTR_INV = "Buscá cómo se calculan la monotonía y el strain."
INSTR_ANA = "Calculá monotonía, strain y ACWR de cargas_j07.csv."


def modelos_flujo_completo() -> Modelos:
    supervisor = ModeloGuionado(decisiones=[
        decision("investigador", INSTR_INV, "sin aportes todavía"),
        decision("analista", INSTR_ANA, "R1 cumple: cita haddad-2017"),
        decision("FINALIZAR", "", "R1-R4 cumplen"),
    ], recibido=[])
    investigador = ModeloGuionado(respuestas=[
        llamada("buscar_evidencia", {"consulta": "training monotony strain"}, "b1"),
        llamada("ficha_fuente", {"paper_id": "haddad-2017"}, "f1"),
        AIMessage(content="HALLAZGOS: monotonía = media/DE [haddad-2017 p.4]"),
    ], recibido=[])
    analista = ModeloGuionado(respuestas=[
        llamada("validar_registro", {"archivo": "no_existe.csv"}, "v0"),  # error de argumentos
        llamada("validar_registro", {"archivo": "cargas_j07.csv"}, "v1"),
        llamada("calcular_indicadores", {"archivo": "cargas_j07.csv"}, "c1"),
        AIMessage(content="RESULTADOS: semana 4 monotonía 2.43, ACWR 1.43"),
    ], recibido=[])
    sintetizador = ModeloGuionado(respuestas=[AIMessage(content="Respuesta final integrada [haddad-2017 p.4]")],
                                  recibido=[])
    return Modelos(supervisor, investigador, analista, sintetizador)


@pytest.fixture
def settings(tmp_path: Path) -> config.Settings:
    evidencia.usar_buscador(BibliotecaEnMemoria())
    yield config.Settings(espera_reintento_s=0.0, checkpoint_db=tmp_path / "checkpoints.sqlite")
    evidencia.usar_buscador(None)


def correr(coro):
    return asyncio.run(coro)


# ---------------------------------------------------------------------------
# Flujo de delegación
# ---------------------------------------------------------------------------
def test_delegacion_completa_estado_compartido_y_reintento(settings: config.Settings) -> None:
    modelos = modelos_flujo_completo()

    async def escenario():
        async with abrir_orquestador(settings, modelos, InyectorFallas("buscar_evidencia:1")) as app:
            traza = await ejecutar_turno(app, "Pregunta de dos dominios", "t1", settings.recursion_limit)
            estado = (await app.aget_state({"configurable": {"thread_id": "t1"}})).values
        return traza, estado

    traza, estado = correr(escenario())
    aportes = estado["contribuciones"]
    assert [c["agente"] for c in aportes] == ["investigador", "analista"]
    assert [d["siguiente"] for d in estado["decisiones"]] == ["investigador", "analista", "FINALIZAR"]
    assert estado["tarea_completa"] is True and traza.respuesta.startswith("Respuesta final")

    # Reintento tras falla transitoria: misma llamada, 2 intentos, el error queda registrado.
    busqueda = aportes[0]["herramientas"][0]
    assert busqueda["estado"] == "ok" and busqueda["intentos"] == 2
    assert "FallaTransitoriaSimulada" in busqueda["errores_previos"][0]
    assert aportes[0]["fuentes"] == ["haddad-2017 p.4"]

    # Error de argumentos: vuelve al LLM (status error) y el agente corrige.
    estados_analista = [(h["herramienta"], h["estado"]) for h in aportes[1]["herramientas"]]
    assert estados_analista[:2] == [("validar_registro", "error"), ("validar_registro", "ok")]
    calculo = aportes[1]["herramientas"][2]["resultado"]
    assert calculo["acwr"]["acwr_promedios_moviles"] == 1.43

    # El hilo persistido solo tiene el diálogo: ningún ToolMessage ni tool_call de los especialistas.
    assert [type(m) for m in estado["messages"]] == [HumanMessage, AIMessage]
    assert not any(getattr(m, "tool_calls", None) for m in estado["messages"])


def test_especialista_recibe_solo_su_instruccion(settings: config.Settings) -> None:
    modelos = modelos_flujo_completo()

    async def escenario():
        async with abrir_orquestador(settings, modelos) as app:
            await ejecutar_turno(app, "PREGUNTA ORIGINAL DEL USUARIO", "t2", settings.recursion_limit)

    correr(escenario())
    primera = modelos.investigador.recibido[0]
    assert isinstance(primera[0], SystemMessage)
    humanos = [m.text for m in primera if isinstance(m, HumanMessage)]
    assert humanos == [INSTR_INV]  # ni la pregunta original ni los aportes de otros
    assert "PREGUNTA ORIGINAL" in modelos.supervisor.recibido[0][1].text  # el supervisor sí la ve


# ---------------------------------------------------------------------------
# Memoria entre reinicios
# ---------------------------------------------------------------------------
def test_memoria_al_reabrir_la_base(settings: config.Settings) -> None:
    async def primera_sesion():
        async with abrir_orquestador(settings, modelos_flujo_completo()) as app:
            await ejecutar_turno(app, "Analizá cargas_j07.csv con evidencia", "j07", settings.recursion_limit)

    correr(primera_sesion())  # se cierra la conexión a SQLite, como al terminar el proceso

    supervisor = ModeloGuionado(decisiones=[
        decision("analista", "Proyectá cargas_j07.csv con factor 0.7"), decision("FINALIZAR"),
    ], recibido=[])
    analista = ModeloGuionado(respuestas=[
        llamada("proyectar_semana", {"archivo": "cargas_j07.csv", "factor": 0.7}, "p1"),
        AIMessage(content="Proyectado: ACWR baja"),
    ], recibido=[])
    sintetizador = ModeloGuionado(respuestas=[AIMessage(content="Con -30 % el ACWR baja.")], recibido=[])

    async def segunda_sesion():
        async with abrir_orquestador(settings, Modelos(supervisor, analista, analista, sintetizador)) as app:
            traza = await ejecutar_turno(app, "¿Y si bajamos 30 %?", "j07", settings.recursion_limit)
            estado = (await app.aget_state({"configurable": {"thread_id": "j07"}})).values
        return traza, estado

    traza, estado = correr(segunda_sesion())
    assert traza.memoria_previa["checkpoint_encontrado"] and traza.memoria_previa["contribuciones"] == 2
    contexto_supervisor = supervisor.recibido[0][1].text
    assert "cargas_j07.csv" in contexto_supervisor  # el diálogo anterior volvió del checkpoint
    assert estado["turno"] == 2 and len(estado["messages"]) == 4
    assert [c["turno"] for c in estado["contribuciones"]] == [1, 1, 2]


# ---------------------------------------------------------------------------
# Condiciones de parada y robustez
# ---------------------------------------------------------------------------
def test_guarda_evita_el_supervisor_infinito(settings: config.Settings) -> None:
    supervisor = ModeloGuionado(decisiones=[decision("investigador", INSTR_INV, "no alcanza, de nuevo")],
                                recibido=[], repetir=True)
    investigador = ModeloGuionado(respuestas=[AIMessage(content="HALLAZGOS: nada nuevo")], recibido=[], repetir=True)
    sintetizador = ModeloGuionado(respuestas=[AIMessage(content="Cierre con lo disponible")], recibido=[])

    async def escenario():
        async with abrir_orquestador(settings, Modelos(supervisor, investigador, investigador, sintetizador)) as app:
            traza = await ejecutar_turno(app, "Algo", "loop", settings.recursion_limit)
            estado = (await app.aget_state({"configurable": {"thread_id": "loop"}})).values
        return traza, estado

    traza, estado = correr(escenario())
    assert traza.error is None and traza.respuesta == "Cierre con lo disponible"
    assert len(estado["contribuciones"]) == 1 + settings.max_revisiones_por_agente
    assert "MAX_REVISIONES_POR_AGENTE" in estado["decisiones"][-1]["forzado_por"]


def test_tope_de_pasos_fuerza_la_sintesis(settings: config.Settings) -> None:
    alterna = [decision("investigador", INSTR_INV), decision("analista", INSTR_ANA)]
    supervisor = ModeloGuionado(decisiones=alterna * 5, recibido=[])
    especialista = ModeloGuionado(respuestas=[AIMessage(content="listo")], recibido=[], repetir=True)
    sintetizador = ModeloGuionado(respuestas=[AIMessage(content="fin")], recibido=[])
    ajustes = config.Settings(espera_reintento_s=0.0, checkpoint_db=settings.checkpoint_db,
                              max_pasos_supervisor=3, max_revisiones_por_agente=5)

    async def escenario():
        async with abrir_orquestador(ajustes, Modelos(supervisor, especialista, especialista, sintetizador)) as app:
            await ejecutar_turno(app, "Algo", "pasos", ajustes.recursion_limit)
            return (await app.aget_state({"configurable": {"thread_id": "pasos"}})).values

    estado = correr(escenario())
    assert estado["pasos_supervisor"] == 3 and len(estado["contribuciones"]) == 2
    assert "MAX_PASOS_SUPERVISOR" in estado["decisiones"][-1]["forzado_por"]


def test_corte_por_recursion_limit_repara_el_hilo(settings: config.Settings) -> None:
    modelos = modelos_flujo_completo()

    async def escenario():
        async with abrir_orquestador(settings, modelos) as app:
            # preparar(1) supervisor(2) investigador(3) supervisor(4) -> el analista ya no entra
            cortado = await ejecutar_turno(app, "Pregunta", "corte", recursion_limit=4)
            modelos.supervisor.decisiones = [decision("analista", INSTR_ANA), decision("FINALIZAR")]
            modelos.sintetizador.respuestas = [AIMessage(content="Completado")]
            siguiente = await ejecutar_turno(app, "Continuá", "corte", settings.recursion_limit)
            return cortado, siguiente

    cortado, siguiente = correr(escenario())
    assert cortado.error and cortado.reparacion["nodos_pendientes_antes"] == ["analista"]
    assert cortado.reparacion["nodos_pendientes_despues"] == [] and cortado.reparacion["hilo_consistente"]
    assert cortado.reparacion["aportes_conservados"] == ["t1-investigador-1"]
    assert siguiente.error is None and siguiente.respuesta == "Completado"


def test_reparar_hilo_cancela_llamadas_huerfanas(settings: config.Settings) -> None:
    async def escenario():
        async with abrir_orquestador(settings, modelos_flujo_completo()) as app:
            cfg = {"configurable": {"thread_id": "huerfana"}}
            # Simula el problema de la Pre-entrega 5: un AIMessage con tool_call sin su ToolMessage.
            await app.aupdate_state(cfg, {"messages": [
                HumanMessage("hola"),
                AIMessage(content="", id="ai-colgado", tool_calls=[
                    {"name": "buscar_evidencia", "args": {"consulta": "x"}, "id": "sin-resp"}]),
            ], "turno": 1}, as_node="preparar_turno")
            reporte = await reparar_hilo(app, "huerfana")
            mensajes = (await app.aget_state(cfg)).values["messages"]
            return reporte, mensajes

    reporte, mensajes = correr(escenario())
    assert reporte["llamadas_huerfanas_canceladas"] == ["buscar_evidencia"] and reporte["hilo_consistente"]
    assert reporte["nodos_pendientes_antes"] == ["supervisor"] and reporte["nodos_pendientes_despues"] == []
    reparado = next(m for m in mensajes if m.id == "ai-colgado")
    assert reparado.tool_calls == [] and "canceladas" in reparado.text
    assert not any(isinstance(m, ToolMessage) for m in mensajes)


def test_especialista_cortado_queda_incompleto_sin_contaminar(settings: config.Settings) -> None:
    supervisor = ModeloGuionado(decisiones=[decision("investigador", INSTR_INV), decision("FINALIZAR")], recibido=[])
    en_bucle = ModeloGuionado(respuestas=[llamada("buscar_evidencia", {"consulta": "x"}, "b")],
                              recibido=[], repetir=True)
    sintetizador = ModeloGuionado(respuestas=[AIMessage(content="Parcial")], recibido=[])
    ajustes = config.Settings(espera_reintento_s=0.0, checkpoint_db=settings.checkpoint_db,
                              recursion_limit_especialista=5)

    async def escenario():
        async with abrir_orquestador(ajustes, Modelos(supervisor, en_bucle, en_bucle, sintetizador)) as app:
            await ejecutar_turno(app, "Algo", "inc", ajustes.recursion_limit)
            return (await app.aget_state({"configurable": {"thread_id": "inc"}})).values

    estado = correr(escenario())
    aporte = estado["contribuciones"][0]
    assert aporte["estado"] == "incompleto" and "recursion_limit" in aporte["nota"]
    assert aporte["herramientas"]  # conserva lo que alcanzó a hacer
    assert not any(getattr(m, "tool_calls", None) for m in estado["messages"])


# ---------------------------------------------------------------------------
# Herramientas
# ---------------------------------------------------------------------------
def test_calculos_de_carga() -> None:
    r = cargas.calcular("cargas_j07.csv")
    semana4 = r["semanas"][-1]
    assert semana4["carga_total_ua"] == 3455.0 and semana4["monotonia"] == 2.43 and semana4["strain"] == 8405.9
    assert r["acwr"]["carga_cronica_promedio_semanal_28d_ua"] == 2421.2
    assert r["acwr"]["acwr_promedios_moviles"] == 1.43
    assert [f["linea"] for f in r["filas_excluidas"]] == [11]  # rpe 30 fuera de la escala CR-10
    p = cargas.proyectar("cargas_j07.csv", 0.7)
    assert p["proyectado"]["semana"]["carga_total_ua"] == pytest.approx(3455 * 0.7, abs=0.5)


def test_herramientas_rechazan_entradas_invalidas() -> None:
    with pytest.raises(ValueError):
        cargas.ruta_segura("../config.py")
    with pytest.raises(FileNotFoundError):
        cargas.ruta_segura("otro_atleta.csv")
    with pytest.raises(ValueError):
        cargas.proyectar("cargas_j07.csv", 5)


def test_umbral_de_similitud_marca_sin_evidencia(settings: config.Settings) -> None:
    evidencia.usar_buscador(BibliotecaEnMemoria(score=0.61))
    r = evidencia.buscar("dosis de cafeína", 4, settings)
    assert r["sin_evidencia"] is True and r["mejor_similitud"] == 0.61
