"""Lógica de cómputo del Analista: validación del registro y cálculo de indicadores de carga.

Fórmulas (todas aparecen en los papers del índice de la Pre-entrega 4):
- Carga de la sesión (session-RPE de Foster): RPE (escala CR-10) x minutos, en unidades
  arbitrarias (UA). Haddad et al. 2017.
- Monotonía semanal: media de la carga diaria / desvío estándar de la carga diaria. Haddad 2017.
- Strain semanal: carga semanal total x monotonía. Haddad 2017.
- ACWR (Acute:Chronic Workload Ratio): carga aguda / carga crónica. Rossi et al. 2018
  (citando a Hulin). Acá: aguda = suma de los últimos 7 días; crónica = promedio semanal
  de los últimos 28 días (versión "acoplada": la semana aguda está dentro de la crónica).
- EWMA (media móvil exponencial): alfa = 2 / (span + 1). Rossi 2018.

Esta capa no interpreta riesgos: solo calcula. La interpretación la hace el sintetizador
con la evidencia que trajo el Investigador.
"""

from __future__ import annotations

import csv
import statistics
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, ValidationError, field_validator

import config

COLUMNAS = ("fecha", "sesion", "rpe", "minutos")
DIAS_CRONICO = 28


class RegistroSesion(BaseModel):
    """Esquema de una fila del registro diario de cargas."""

    fecha: date
    sesion: str = Field(min_length=1, description="entrenamiento, partido, descanso...")
    rpe: float = Field(ge=0, le=10, description="Escala CR-10 modificada por Foster (0 a 10)")
    minutos: int = Field(ge=0, le=300)

    @field_validator("sesion")
    @classmethod
    def _sin_espacios(cls, valor: str) -> str:
        return valor.strip()


def ruta_segura(archivo: str) -> Path:
    """Solo se leen archivos .csv dentro de data/ (la herramienta no puede salir de esa carpeta)."""
    ruta = (config.DATA_DIR / Path(archivo).name).resolve()
    if ruta.parent != config.DATA_DIR.resolve() or ruta.suffix.lower() != ".csv":
        raise ValueError("Solo se aceptan archivos .csv de la carpeta data/ (ej. 'cargas_j07.csv').")
    if not ruta.exists():
        disponibles = sorted(p.name for p in config.DATA_DIR.glob("*.csv"))
        raise FileNotFoundError(f"No existe data/{ruta.name}. Archivos disponibles: {disponibles}")
    return ruta


def leer_registro(archivo: str) -> dict[str, Any]:
    """Valida cada fila contra el esquema y devuelve las válidas y el detalle de las inválidas."""
    ruta = ruta_segura(archivo)
    with ruta.open(encoding="utf-8", newline="") as f:
        lector = csv.DictReader(f)
        faltantes = [c for c in COLUMNAS if c not in (lector.fieldnames or [])]
        if faltantes:
            raise ValueError(f"Al CSV le faltan columnas obligatorias: {faltantes}. Esperadas: {list(COLUMNAS)}")
        filas = list(lector)

    validas: dict[date, RegistroSesion] = {}
    invalidas: list[dict[str, Any]] = []
    duplicadas: list[str] = []
    for n, fila in enumerate(filas, start=2):  # línea 1 = encabezado
        try:
            registro = RegistroSesion(**{c: (fila.get(c) or "").strip() for c in COLUMNAS})
        except ValidationError as e:
            errores = [f"{'.'.join(map(str, err['loc']))}: {err['msg']}" for err in e.errors()]
            invalidas.append({"linea": n, "fila": fila, "errores": errores})
            continue
        if registro.fecha in validas:
            duplicadas.append(registro.fecha.isoformat())
            invalidas.append({"linea": n, "fila": fila, "errores": ["fecha duplicada"]})
            continue
        validas[registro.fecha] = registro

    fechas = sorted(validas)
    dias_sin_registro: list[str] = []
    if fechas:
        dia = fechas[0]
        while dia <= fechas[-1]:
            if dia not in validas:
                dias_sin_registro.append(dia.isoformat())
            dia += timedelta(days=1)
    return {
        "archivo": ruta.name,
        "filas_totales": len(filas),
        "filas_validas": len(validas),
        "filas_invalidas": invalidas,
        "fechas_duplicadas": duplicadas,
        "dias_sin_registro": dias_sin_registro,
        "periodo": {"desde": fechas[0].isoformat(), "hasta": fechas[-1].isoformat()} if fechas else None,
        "_validas": validas,
    }


def _serie_diaria(validas: dict[date, RegistroSesion], fin: date, dias: int) -> list[tuple[date, float]]:
    """Carga diaria (RPE x minutos) de los `dias` que terminan en `fin`. Día sin registro = 0."""
    inicio = fin - timedelta(days=dias - 1)
    serie = []
    for i in range(dias):
        dia = inicio + timedelta(days=i)
        r = validas.get(dia)
        serie.append((dia, round(r.rpe * r.minutos, 1) if r else 0.0))
    return serie


def _semana(cargas: list[float], desde: date) -> dict[str, Any]:
    total = sum(cargas)
    media = statistics.mean(cargas)
    desvio = statistics.stdev(cargas)  # desvío muestral de las 7 cargas diarias
    monotonia = media / desvio if desvio > 0 else None
    return {
        "desde": desde.isoformat(),
        "hasta": (desde + timedelta(days=6)).isoformat(),
        "carga_total_ua": round(total, 1),
        "carga_media_diaria_ua": round(media, 1),
        "desvio_diario_ua": round(desvio, 1),
        "monotonia": round(monotonia, 2) if monotonia is not None else None,
        "strain": round(total * monotonia, 1) if monotonia is not None else None,
        "sesiones_con_carga": sum(1 for c in cargas if c > 0),
    }


def _ewma(valores: list[float], span: int) -> float:
    alfa = 2 / (span + 1)
    actual = valores[0]
    for v in valores[1:]:
        actual = alfa * v + (1 - alfa) * actual
    return actual


def indicadores_de_serie(serie: list[tuple[date, float]]) -> dict[str, Any]:
    """Semanas, monotonía, strain y ACWR a partir de 28 días de carga diaria."""
    if len(serie) != DIAS_CRONICO:
        raise ValueError(f"Se necesitan exactamente {DIAS_CRONICO} días de carga diaria.")
    cargas = [c for _, c in serie]
    semanas = [_semana(cargas[i : i + 7], serie[i][0]) for i in range(0, DIAS_CRONICO, 7)]
    aguda = semanas[-1]["carga_total_ua"]
    cronica = statistics.mean(s["carga_total_ua"] for s in semanas)
    ewma_aguda = _ewma(cargas, span=7)
    ewma_cronica = _ewma(cargas, span=28)
    return {
        "semanas": semanas,
        "acwr": {
            "carga_aguda_7d_ua": round(aguda, 1),
            "carga_cronica_promedio_semanal_28d_ua": round(cronica, 1),
            "acwr_promedios_moviles": round(aguda / cronica, 2) if cronica else None,
            "acwr_ewma": round(ewma_aguda / ewma_cronica, 2) if ewma_cronica else None,
        },
    }


FORMULAS = {
    "carga_sesion": "RPE (CR-10) x minutos = UA (session-RPE de Foster; Haddad 2017)",
    "monotonia": "media de la carga diaria de la semana / desvío estándar (muestral) de esa carga (Haddad 2017)",
    "strain": "carga semanal total x monotonía (Haddad 2017)",
    "acwr_promedios_moviles": "carga de los últimos 7 días / promedio semanal de los últimos 28 días (acoplado)",
    "acwr_ewma": "EWMA(span=7) / EWMA(span=28) de la carga diaria, alfa = 2/(span+1) (Rossi 2018)",
}


def calcular(archivo: str, fecha_fin: str | None = None) -> dict[str, Any]:
    datos = leer_registro(archivo)
    validas = datos.pop("_validas")
    if not validas:
        raise ValueError("El registro no tiene filas válidas: no se puede calcular nada.")
    fin = date.fromisoformat(fecha_fin) if fecha_fin else max(validas)
    serie = _serie_diaria(validas, fin, DIAS_CRONICO)
    excluidas = [i for i in datos["filas_invalidas"] if fin - timedelta(days=27) <= _fecha_o_none(i) <= fin]
    sin_registro = [d for d in datos["dias_sin_registro"] if serie[0][0].isoformat() <= d <= fin.isoformat()]
    advertencias = [
        "Con 28 días de datos el EWMA crónico todavía no se estabiliza: tomá acwr_ewma como referencia, "
        "no como valor definitivo.",
    ]
    if excluidas:
        advertencias.append(
            f"{len(excluidas)} fila(s) inválida(s) del período quedaron EXCLUIDAS (cuentan como carga 0): "
            "corregilas en el CSV para un cálculo exacto."
        )
    return {
        "archivo": datos["archivo"],
        "periodo_analizado": {"desde": serie[0][0].isoformat(), "hasta": fin.isoformat()},
        **indicadores_de_serie(serie),
        "carga_diaria_ultimos_7_dias": [{"fecha": d.isoformat(), "carga_ua": c} for d, c in serie[-7:]],
        "filas_excluidas": [{"linea": i["linea"], "errores": i["errores"]} for i in excluidas],
        "dias_sin_registro_en_periodo": sin_registro,
        "formulas": FORMULAS,
        "advertencias": advertencias,
    }


def _fecha_o_none(invalida: dict[str, Any]) -> date:
    try:
        return date.fromisoformat((invalida["fila"].get("fecha") or "").strip())
    except ValueError:
        return date.min


def proyectar(archivo: str, factor: float, fecha_fin: str | None = None) -> dict[str, Any]:
    """Escenario: la semana siguiente repite la última semana multiplicada por `factor`."""
    if not 0 <= factor <= 3:
        raise ValueError("factor debe estar entre 0 y 3 (ej. 0.7 = bajar 30 %, 1.2 = subir 20 %).")
    datos = leer_registro(archivo)
    validas = datos.pop("_validas")
    if not validas:
        raise ValueError("El registro no tiene filas válidas.")
    fin = date.fromisoformat(fecha_fin) if fecha_fin else max(validas)
    serie = _serie_diaria(validas, fin, DIAS_CRONICO)
    actual = indicadores_de_serie(serie)
    nueva_semana = [(d + timedelta(days=7), round(c * factor, 1)) for d, c in serie[-7:]]
    proyectada = indicadores_de_serie(serie[7:] + nueva_semana)
    return {
        "archivo": datos["archivo"],
        "supuesto": f"la semana del {nueva_semana[0][0]} al {nueva_semana[-1][0]} repite la última semana x {factor}",
        "actual": {"semana": actual["semanas"][-1], "acwr": actual["acwr"]},
        "proyectado": {"semana": proyectada["semanas"][-1], "acwr": proyectada["acwr"]},
        "formulas": FORMULAS,
    }


def validar(archivo: str) -> dict[str, Any]:
    datos = leer_registro(archivo)
    datos.pop("_validas")
    datos["valido"] = not datos["filas_invalidas"]
    return datos
