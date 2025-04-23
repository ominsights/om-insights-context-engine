# server/mcp_server/tools/sales_tools.py

from mcp.server.fastmcp import FastMCP
from fastmcp_context_engine.service.retriever_factory import RetrieverFactory


def register_tools(mcp: FastMCP, retriever_factory: RetrieverFactory):
    @mcp.tool()
    def get_top_selling_products(region: str, month: str, limit: int = 5):
        """
        Tool to fetch Top N Selling Products for a region/month.
        """
        retriever = retriever_factory.get_retriever("sales")
        return retriever.get_top_selling_products(region=region, month=month, limit=limit)