import httpx2   # viene instalado con fastmcp
from fastmcp import FastMCP
from fastmcp.server.providers.openapi import RouteMap, MCPType

SERVICIOS = {
    "availability": "http://localhost:8004",
    "reservations": "http://localhost:8005",
    "rides": "http://localhost:8006",
    "history": "http://localhost:8007",
    "maintenance": "http://localhost:8008",
}

mcp = FastMCP("urbanmove")

for nombre, url in SERVICIOS.items():
    spec = httpx2.get(f"{url}/openapi.json").json()
    sub = FastMCP.from_openapi(
        spec,
        client=httpx2.AsyncClient(base_url=url),
        name=nombre,
        route_maps=[
            # endpoints que NO quieres que use el agente
            RouteMap(pattern=r".*/health", mcp_type=MCPType.EXCLUDE),
            RouteMap(pattern=r".*expire.*", mcp_type=MCPType.EXCLUDE),
        ],
    )
    mcp.mount(sub, namespace=nombre)

if __name__ == "__main__":
    mcp.run()