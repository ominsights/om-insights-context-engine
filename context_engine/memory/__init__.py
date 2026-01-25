# This is an __init__.py file
#
# Memory/
#
# This directory contains the summarization and session memory logic.
#
# Files:
#   • summarizer.py: Responsible for building long-term business summaries, capturing essential information over time.
#   • compressor.py: Trims session history into a concise ~300-token slim_summary, ensuring efficient storage and retrieval.
#   • business_memory_store.py: Connects to various storage backends such as Redis, DynamoDB, and MongoDB, facilitating flexible memory management.
#   • session_memory_store_impl.py: Manages memory settings, including Time-To-Live (TTL), limits, and cleanup logic to maintain optimal performance.
#
# Future Enhancements:
#   • Add memory ranking with importance scoring to prioritize critical information.
#   • Implement TTL-based memory decay per session to automatically manage memory lifecycle.
#   • Develop token-efficient memory routing to load only relevant history, optimizing resource usage.
#   • Introduce pluggable memory backends, such as Pinecone, to expand storage options and capabilities.