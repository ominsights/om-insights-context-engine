# server/mcp_server/retrievers/sales_retriever.py

from mcp.server.fastmcp import FastMCP
from fastmcp_context_engine.service.retriever_factory import RetrieverFactory


def register_retrievers(mcp: FastMCP, retriever_factory: RetrieverFactory):
    @mcp.resource("sales://region/{region}/month/{month}")
    def get_sales_data(region: str, month: str):
        """
        Raw Sales Data Retriever for context injection.
        """
        retriever = retriever_factory.get_retriever("sales")
        return retriever.get_sales_data(region=region, month=month)