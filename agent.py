"""Agente conversacional de UrbanMove.

Un modelo de OpenAI conversa con el usuario y, cuando lo necesita, llama a las
herramientas del servidor MCP (mcp_server.py), que a su vez consultan los
microservicios de UrbanMove.

Uso (con UrbanMove levantado y el entorno virtual activado):
    python agent.py
"""

import asyncio
import json
import os
from pathlib import Path

from dotenv import load_dotenv
from fastmcp import Client
from openai import AsyncOpenAI

load_dotenv()

MODELO = os.getenv("OPENAI_MODEL", "gemini-3.1-flash-lite")
SERVIDOR_MCP = os.getenv("MCP_SERVER", "mcp_server.py")
MAX_PASOS = 8  # máximo de vueltas modelo <-> herramientas por cada mensaje del usuario

SISTEMA = (
    "Eres el asistente de UrbanMove, un servicio de alquiler de bicicletas (BIKE) y "
    "patinetes (SCOOTER) por zonas de la ciudad. Usa las herramientas para consultar "
    "datos y hacer operaciones; no inventes identificadores ni resultados. "
    "Si te falta un dato necesario (por ejemplo el user_id o la zona), pídeselo al usuario. "
    "Si una herramienta devuelve un error, explícaselo al usuario con claridad y, si "
    "tiene sentido, propón una alternativa. Responde siempre en español y de forma breve."
)

cliente_openai = AsyncOpenAI()


def a_formato_openai(herramienta) -> dict:
    """Convierte una herramienta MCP al formato de 'function tools' de OpenAI."""
    return {
        "type": "function",
        "function": {
            "name": herramienta.name,
            "description": (herramienta.description or "")[:1000],
            "parameters": herramienta.input_schema,
        },
    }


async def ejecutar_herramienta(mcp: Client, nombre: str, args: dict) -> str:
    """Ejecuta una herramienta MCP y devuelve su resultado como texto para el modelo."""
    try:
        res = await mcp.call_tool(nombre, args, raise_on_error=False)
    except Exception as exc:  # noqa: BLE001
        return json.dumps({"error": f"No se pudo ejecutar la herramienta: {exc}"})
    texto = "".join(getattr(parte, "text", "") for parte in res.content)
    if getattr(res, "is_error", False):
        return json.dumps({"error": texto or "La herramienta falló"})
    return texto or "{}"


async def responder(mcp: Client, herramientas: list, mensajes: list) -> str:
    """Un turno completo: el modelo puede encadenar varias llamadas a herramientas."""
    for _ in range(MAX_PASOS):
        print(f"[MODELO] petición a {MODELO} ({len(mensajes)} mensajes en el historial)")
        resp = await cliente_openai.chat.completions.create(
            model=MODELO, messages=mensajes, tools=herramientas
        )
        msg = resp.choices[0].message

        if not msg.tool_calls:
            mensajes.append({"role": "assistant", "content": msg.content})
            return msg.content or ""

        mensajes.append(
            {
                "role": "assistant",
                "content": msg.content,
                "tool_calls": [
                    {
                        "id": t.id,
                        "type": "function",
                        "function": {"name": t.function.name, "arguments": t.function.arguments},
                    }
                    for t in msg.tool_calls
                ],
            }
        )

        for llamada in msg.tool_calls:
            nombre = llamada.function.name
            try:
                args = json.loads(llamada.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {}
            print(f"[TOOL]   {nombre}({json.dumps(args, ensure_ascii=False)})")
            salida = await ejecutar_herramienta(mcp, nombre, args)
            print(f"[TOOL]   -> {salida[:300]}")
            mensajes.append({"role": "tool", "tool_call_id": llamada.id, "content": salida})

    return "He necesitado demasiados pasos para responder. ¿Puedes reformular la petición?"


async def main() -> None:
    # Arranca mcp_server.py como subproceso y se conecta a él por stdio.
    async with Client(Path(SERVIDOR_MCP)) as mcp:
        herramientas = [a_formato_openai(t) for t in await mcp.list_tools()]
        print(f"Herramientas MCP cargadas: {len(herramientas)}")
        print("Escribe tu mensaje ('salir' para terminar).\n")

        mensajes = [{"role": "system", "content": SISTEMA}]
        while True:
            try:
                texto = input("Tú: ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if texto.lower() in ("salir", "exit", "quit"):
                break
            if not texto:
                continue

            antes = len(mensajes)
            mensajes.append({"role": "user", "content": texto})
            try:
                respuesta = await responder(mcp, herramientas, mensajes)
            except Exception as exc:  # noqa: BLE001
                print(f"[ERROR] {exc}")
                del mensajes[antes:]  # descarta el turno que falló para no corromper el historial
                continue
            print(f"\nAgente: {respuesta}\n")


if __name__ == "__main__":
    asyncio.run(main())
