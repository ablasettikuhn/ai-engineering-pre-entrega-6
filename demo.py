"""Demo del flujo de delegación, en tres fases que dejan evidencia en trazas/.

    python demo.py --fase 1   Delegación completa: supervisor -> investigador -> analista -> síntesis.
                              La primera búsqueda falla a propósito (FALLA_SIMULADA) para que la
                              traza real muestre el reintento.
    python demo.py --fase 2   Memoria entre reinicios: OTRO proceso, mismo thread_id. La pregunta no
                              menciona el archivo: el orquestador lo recupera del checkpoint.
    python demo.py --fase 3   Corte por recursion_limit + reparación del hilo + turno siguiente OK.

Cada fase escribe trazas/faseN_*.log (legible) y trazas/faseN_*.json (completo), y verifica
automáticamente lo que tiene que demostrar (PASA / FALLA).
"""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import json
import os
import sys
from typing import Any

import config
from agents.common import InyectorFallas
from runner import abrir_orquestador, ejecutar_turno, guardar_traza

THREAD_PRINCIPAL = "demo-j07"
THREAD_CORTE = "demo-corte"

PREGUNTA_1 = (
    "Para el jugador J07 (archivo cargas_j07.csv): ¿qué dicen los papers sobre cómo se calculan "
    "e interpretan la monotonía, el strain y el ACWR? Después calculá esos indicadores para sus "
    "últimas 4 semanas y decime si hay alguna señal de alerta según esa evidencia."
)
PREGUNTA_2 = "Si la semana que viene le bajamos la carga un 30 %, ¿cómo quedarían el ACWR y el strain?"
PREGUNTA_3A = "¿Qué dice la evidencia sobre el ACWR y cuánto le da al jugador J07 con el archivo cargas_j07.csv?"
PREGUNTA_3B = "Continuá con lo que faltó."

NOMBRES = {1: "fase1_delegacion", 2: "fase2_memoria_reinicio", 3: "fase3_corte_y_reparacion"}


def _chequeo(nombre: str, ok: bool, detalle: str = "", obligatorio: bool = True) -> dict[str, Any]:
    """Un chequeo obligatorio que falla da FALLA; uno deseable da AVISO (depende de lo que decida el LLM)."""
    resultado = "PASA" if ok else ("FALLA" if obligatorio else "AVISO")
    print(f"  [{resultado}] {nombre}{f' ({detalle})' if detalle else ''}")
    return {"chequeo": nombre, "resultado": resultado, "detalle": detalle}


def _agentes(turno: dict[str, Any]) -> list[str]:
    return [e["agente"] for e in turno["eventos"] if e["tipo"] == "aporte"]


def _reintentos(turno: dict[str, Any]) -> list[str]:
    return [f"{h['herramienta']}: {err}" for e in turno["eventos"] if e["tipo"] == "aporte"
            for h in e["herramientas"] for err in h["errores_previos"]]


async def _borrar_hilo(app, thread_id: str) -> None:
    await app.checkpointer.setup()  # crea las tablas si la base es nueva
    await app.checkpointer.adelete_thread(thread_id)


async def fase_1(settings: config.Settings, simular_falla: bool) -> dict[str, Any]:
    inyector = InyectorFallas("buscar_evidencia:1" if simular_falla else "")
    async with abrir_orquestador(settings, inyector=inyector) as app:
        await _borrar_hilo(app, THREAD_PRINCIPAL)  # la demo arranca siempre de cero
        turno = (await ejecutar_turno(app, PREGUNTA_1, THREAD_PRINCIPAL, settings.recursion_limit)).a_dict()
    agentes = _agentes(turno)
    print("\nVerificaciones fase 1:")
    chequeos = [
        _chequeo("el supervisor delegó al investigador y luego al analista",
                 "investigador" in agentes and "analista" in agentes
                 and agentes.index("investigador") < agentes.index("analista"), " -> ".join(agentes)),
        _chequeo("la traza muestra un reintento tras un error", bool(_reintentos(turno)) or not simular_falla,
                 "; ".join(_reintentos(turno)) or "sin falla simulada"),
        _chequeo("hubo síntesis final", bool(turno["respuesta"])),
    ]
    return {"turnos": [turno], "verificaciones": chequeos}


async def fase_2(settings: config.Settings) -> dict[str, Any]:
    anterior = config.TRAZAS_DIR / f"{NOMBRES[1]}.json"
    pid_anterior = json.loads(anterior.read_text(encoding="utf-8"))["pid"] if anterior.exists() else None
    async with abrir_orquestador(settings) as app:
        turno = (await ejecutar_turno(app, PREGUNTA_2, THREAD_PRINCIPAL, settings.recursion_limit)).a_dict()
    memoria = turno["memoria_previa"]
    agentes = _agentes(turno)
    usa_archivo = any(e["tipo"] == "aporte" and "cargas_j07.csv" in json.dumps(e["herramientas"])
                      for e in turno["eventos"])
    print("\nVerificaciones fase 2:")
    chequeos = [
        _chequeo("es otro proceso (reinicio real)", pid_anterior is not None and pid_anterior != os.getpid(),
                 f"pid fase 1 = {pid_anterior}, pid fase 2 = {os.getpid()}"),
        _chequeo("encontró el checkpoint del thread", memoria["checkpoint_encontrado"],
                 f"{memoria['mensajes']} mensajes, {memoria['contribuciones']} aportes, turno {memoria['ultimo_turno']}"),
        _chequeo("recuperó el archivo del atleta sin que se lo repitan", usa_archivo),
        _chequeo("reutilizó la evidencia previa (no volvió a llamar al investigador)",
                 "investigador" not in agentes, " -> ".join(agentes) or "sin delegaciones", obligatorio=False),
        _chequeo("hubo síntesis final", bool(turno["respuesta"])),
    ]
    return {"pid_fase_1": pid_anterior, "turnos": [turno], "verificaciones": chequeos}


async def fase_3(settings: config.Settings, limite_corte: int) -> dict[str, Any]:
    async with abrir_orquestador(settings) as app:
        await _borrar_hilo(app, THREAD_CORTE)
        cortado = (await ejecutar_turno(app, PREGUNTA_3A, THREAD_CORTE, limite_corte)).a_dict()
        siguiente = (await ejecutar_turno(app, PREGUNTA_3B, THREAD_CORTE, settings.recursion_limit)).a_dict()
    reparacion = cortado["reparacion"] or {}
    print("\nVerificaciones fase 3:")
    chequeos = [
        _chequeo("el turno se cortó por recursion_limit", cortado["error"] is not None, f"límite = {limite_corte}"),
        _chequeo("el hilo quedó consistente tras la reparación", reparacion.get("hilo_consistente", False),
                 f"pendientes {reparacion.get('nodos_pendientes_antes')} -> {reparacion.get('nodos_pendientes_despues')}"),
        _chequeo("el turno siguiente se completó sin errores", siguiente["error"] is None and bool(siguiente["respuesta"])),
    ]
    return {"recursion_limit_corte": limite_corte, "turnos": [cortado, siguiente], "verificaciones": chequeos}


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fase", type=int, choices=(1, 2, 3), required=True)
    parser.add_argument("--sin-falla", action="store_true", help="fase 1 sin la falla simulada")
    parser.add_argument("--limite-corte", type=int, default=4, help="recursion_limit de la fase 3 (default 4)")
    args = parser.parse_args()

    settings = config.cargar_settings()
    if args.fase == 1:
        settings = dataclasses.replace(settings, falla_simulada="")  # la falla la controla el demo
    nombre = NOMBRES[args.fase]
    config.configurar_logging(config.TRAZAS_DIR / f"{nombre}.log")

    if args.fase == 1:
        resultado = await fase_1(settings, simular_falla=not args.sin_falla)
    elif args.fase == 2:
        resultado = await fase_2(settings)
    else:
        resultado = await fase_3(settings, args.limite_corte)

    guardar_traza(nombre, {"fase": args.fase, "pid": os.getpid(), "modelo": f"{settings.llm_provider}:{settings.llm_model}",
                           **resultado})
    with (config.TRAZAS_DIR / f"{nombre}.log").open("a", encoding="utf-8") as f:
        f.write("\nVERIFICACIONES\n")
        for c in resultado["verificaciones"]:
            detalle = f" ({c['detalle']})" if c["detalle"] else ""
            f.write(f"  [{c['resultado']}] {c['chequeo']}{detalle}\n")
    print(f"\nTraza guardada en trazas/{nombre}.log y trazas/{nombre}.json")
    if any(c["resultado"] == "FALLA" for c in resultado["verificaciones"]):
        sys.exit(1)


if __name__ == "__main__":
    asyncio.run(main())
