# service/retrievers/sales_retriever_impl.py

class SalesRetriever:
    """
    Handles all Sales Data Retrieval Logic
    """

    def __init__(self, adk_sales_agent):
        self.adk_sales_agent = adk_sales_agent

    def get_sales_data(self, region: str, month: str):
        """
        Fetch raw sales data for retriever exposure
        """
        # You can hit DB / DynamoDB / OpenSearch / S3 whatever
        return "Hi this is sales data"

    def get_top_selling_products(self, region: str, month: str, limit: int = 5):
        """
        Apply aggregation / filters / smart logic
        """
        return "Hi these are top selling products"

