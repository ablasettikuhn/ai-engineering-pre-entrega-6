"""Chat por consola con el orquestador (memoria persistente por thread_id).

    python main.py --thread mi-consulta                     modo interactivo (salir con "salir")
    python main.py --thread mi-consulta "tu pregunta"       una sola pregunta
"""

from __future__ import annotations

import argparse
import asyncio

import config
from runner import abrir_orquestador, ejecutar_turno


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("pregunta", nargs="?", help="pregunta única (si no se pasa, modo interactivo)")
    parser.add_argument("--thread", default="chat", help="identificador de la conversación (default: chat)")
    args = parser.parse_args()

    settings = config.cargar_settings()
    config.configurar_logging(config.TRAZAS_DIR / f"chat_{args.thread}.log")
    async with abrir_orquestador(settings) as app:
        if args.pregunta:
            await ejecutar_turno(app, args.pregunta, args.thread, settings.recursion_limit)
            return
        print(f"Conversación '{args.thread}'. Escribí 'salir' para terminar.")
        while True:
            pregunta = input("\nVos: ").strip()
            if pregunta.lower() in {"salir", "exit", "quit"}:
                break
            if pregunta:
                await ejecutar_turno(app, pregunta, args.thread, settings.recursion_limit)


if __name__ == "__main__":
    asyncio.run(main())
