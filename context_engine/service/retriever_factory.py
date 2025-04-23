# service/retriever_factory.py
from context_engine.retrievers import SalesRetriever


class RetrieverFactory:
    """
    OmInsights Retriever Factory
    Returns retriever instance based on data_type
    """

    def __init__(self, adk_sales_agent):
        self.sales_retriever = SalesRetriever(adk_sales_agent)

    def get_retriever(self, data_type: str):
        if data_type == "sales":
            return self.sales_retriever

        raise ValueError(f"Unsupported data_type for Retriever: {data_type}")