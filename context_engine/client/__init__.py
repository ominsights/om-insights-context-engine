# client/ — Purpose & Role
#
# The client/ module serves as the entry point between the frontend (or any user query source) and the FastMCP mcp_server.
#
# It functions as:
#   • A lightweight interface layer, which can be implemented using API Gateway, AWS Lambda, or FastAPI.
#
# Responsibilities include:
#   • Parsing incoming payloads to extract necessary information.
#   • Creating an MCPContext or a compatible payload to be processed.
#   • Sending the constructed payload to the MCP orchestration mcp_server for further processing.
#   • Handling and transforming the mcp_server's response if needed, to ensure it meets the frontend's requirements.