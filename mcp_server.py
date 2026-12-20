"""Exposes the CV knowledge base as an MCP server, so any MCP client (Claude Desktop, Cursor, ...)
can query it. Run:  python mcp_server.py   (stdio transport)"""
from mcp.server.mcpserver import MCPServer

from app.config import get_settings
from app.rag import KnowledgeBase

cfg = get_settings()
kb = KnowledgeBase()
kb.add_markdown(cfg.knowledge_file.read_text(encoding="utf-8"))
mcp = MCPServer("syed-cv")


@mcp.tool()
def search_cv(query: str, limit: int = 4) -> list[dict]:
    """Semantic search over Syed's CV. Returns the best-matching passages with relevance scores."""
    return [{"section": h.chunk.title, "text": h.chunk.text, "score": round(h.score, 3)} for h in kb.search(query, k=limit)]


@mcp.tool()
def contact_details() -> dict:
    """How to reach Syed for an interview or job offer."""
    return {"name": cfg.owner_name, "email": cfg.owner_email, "location": "Lahore, Pakistan (remote ready)"}


if __name__ == "__main__":
    mcp.run()
