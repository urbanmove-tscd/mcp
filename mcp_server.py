import httpx2
from fastmcp import FastMCP
from fastmcp.server.providers.openapi import RouteMap, MCPType
import sys

SERVICIOS = {
    "availability": "http://localhost:8004",
    "reservations": "http://localhost:8005",
    "rides": "http://localhost:8006",
    "history": "http://localhost:8007",
    "maintenance": "http://localhost:8008",
}

mcp = FastMCP("urbanmove")

for nombre, url in SERVICIOS.items():
    try:
        spec = httpx2.get(f"{url}/openapi.json", timeout=5).json()
    except Exception:
        print(f"[AVISO] {nombre} no responde en {url}, se omite", file=sys.stderr)
        continue
    sub = FastMCP.from_openapi(
        spec,
        client=httpx2.AsyncClient(base_url=url),
        name=nombre,
    )
    mcp.mount(sub, namespace=nombre)

if __name__ == "__main__":
    mcp.run()