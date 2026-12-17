"""Configuración central del orquestador, leída desde variables de entorno (.env).

Ninguna API key vive en el código: solo en .env (que no se sube a GitHub).
"""

from __future__ import annotations

import logging
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

RAIZ: Path = Path(__file__).resolve().parent
load_dotenv(RAIZ / ".env")

DATA_DIR = RAIZ / "data"
TRAZAS_DIR = RAIZ / "trazas"
FUENTES = DATA_DIR / "fuentes.json"


def _env_int(nombre: str, por_defecto: int) -> int:
    valor = os.getenv(nombre, "").strip()
    return int(valor) if valor else por_defecto


def _env_float(nombre: str, por_defecto: float) -> float:
    valor = os.getenv(nombre, "").strip()
    return float(valor) if valor else por_defecto


@dataclass(frozen=True, slots=True)
class Settings:
    # --- LLM (el mismo modelo para supervisor, especialistas y sintetizador) ---
    llm_provider: str = "google_genai"
    llm_model: str = "gemini-3.5-flash-lite"
    temperatura: float = 0.0
    llm_max_retries: int = 4

    # --- Pinecone: el índice de la Pre-entrega 4 (se reutiliza, no se vuelve a indexar) ---
    index_name: str = "papers-ciencias-deporte"
    pinecone_namespace: str = "papers-cientificos"
    embeddings_model: str = "gemini-embedding-001"
    embeddings_dim: int = 1536
    umbral_similitud: float = 0.70
    top_k_evidencia: int = 4

    # --- Condiciones de parada (evitan el "supervisor infinito") ---
    max_pasos_supervisor: int = 6
    max_revisiones_por_agente: int = 1
    recursion_limit: int = 20
    recursion_limit_especialista: int = 16

    # --- Reintentos de herramientas ante fallas transitorias ---
    reintentos_herramienta: int = 3
    espera_reintento_s: float = 1.0
    # Ej.: "buscar_evidencia:1" hace fallar la primera llamada (para mostrar el reintento).
    falla_simulada: str = ""

    checkpoint_db: Path = field(default=DATA_DIR / "checkpoints.sqlite")

    def __post_init__(self) -> None:
        # El contador de pasos tiene que cortar ANTES que el recursion_limit.
        # Peor caso: preparar + MAX supervisores + (MAX - 1) especialistas + sintetizador.
        minimo = 2 * self.max_pasos_supervisor + 2
        if self.recursion_limit < minimo:
            raise ValueError(
                f"RECURSION_LIMIT={self.recursion_limit} es menor que {minimo}: el grafo se cortaría "
                f"antes de que el supervisor pueda forzar la síntesis (MAX_PASOS_SUPERVISOR="
                f"{self.max_pasos_supervisor}). Subilo o bajá MAX_PASOS_SUPERVISOR."
            )
        if not 0 < self.umbral_similitud < 1:
            raise ValueError("UMBRAL_SIMILITUD debe estar entre 0 y 1.")


def cargar_settings() -> Settings:
    return Settings(
        llm_provider=os.getenv("LLM_PROVIDER", "google_genai").strip(),
        llm_model=os.getenv("LLM_MODEL", "gemini-3.5-flash-lite").strip(),
        temperatura=_env_float("LLM_TEMPERATURE", 0.0),
        llm_max_retries=_env_int("LLM_MAX_RETRIES", 4),
        index_name=os.getenv("INDEX_NAME", "papers-ciencias-deporte").strip(),
        pinecone_namespace=os.getenv("PINECONE_NAMESPACE", "papers-cientificos").strip(),
        embeddings_model=os.getenv("EMBEDDINGS_MODEL", "gemini-embedding-001").strip(),
        embeddings_dim=_env_int("EMBEDDINGS_DIM", 1536),
        umbral_similitud=_env_float("UMBRAL_SIMILITUD", 0.70),
        top_k_evidencia=_env_int("TOP_K_EVIDENCIA", 4),
        max_pasos_supervisor=_env_int("MAX_PASOS_SUPERVISOR", 6),
        max_revisiones_por_agente=_env_int("MAX_REVISIONES_POR_AGENTE", 1),
        recursion_limit=_env_int("RECURSION_LIMIT", 20),
        recursion_limit_especialista=_env_int("RECURSION_LIMIT_ESPECIALISTA", 16),
        reintentos_herramienta=_env_int("REINTENTOS_HERRAMIENTA", 3),
        espera_reintento_s=_env_float("ESPERA_REINTENTO_S", 1.0),
        falla_simulada=os.getenv("FALLA_SIMULADA", "").strip(),
        checkpoint_db=RAIZ / os.getenv("CHECKPOINT_DB", "data/checkpoints.sqlite"),
    )


def crear_llm(settings: Settings):
    """Chat model según LLM_PROVIDER (google_genai, anthropic u openai)."""
    from langchain.chat_models import init_chat_model

    return init_chat_model(
        settings.llm_model,
        model_provider=settings.llm_provider,
        temperature=settings.temperatura,
        # Reintentos del cliente ante 429 / 5xx de la API (capa gratuita de Gemini).
        max_retries=settings.llm_max_retries,
    )


def configurar_logging(archivo: Path | None = None) -> None:
    """Log en consola y, opcionalmente, en un archivo de trazas (se reemplaza en cada corrida)."""
    formato = logging.Formatter("%(asctime)s | %(message)s", datefmt="%H:%M:%S")
    raiz = logging.getLogger()
    raiz.handlers.clear()
    raiz.setLevel(logging.WARNING)
    consola = logging.StreamHandler(sys.stdout)
    consola.setFormatter(formato)
    handlers: list[logging.Handler] = [consola]
    if archivo:
        archivo.parent.mkdir(parents=True, exist_ok=True)
        en_archivo = logging.FileHandler(archivo, mode="w", encoding="utf-8")
        en_archivo.setFormatter(formato)
        handlers.append(en_archivo)
    for nombre in ("orquestador", "herramientas"):
        logger = logging.getLogger(nombre)
        logger.handlers = handlers
        logger.setLevel(logging.INFO)
        logger.propagate = False
    # En Windows la consola puede no ser UTF-8: evita que las flechas o tildes rompan el print.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
