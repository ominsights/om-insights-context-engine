# Event_model.py
#
# 🧠Defines the shape of the request from the frontend.
#
# This file contains Pydantic models, such as OmQueryEvent, which are crucial for:
#   • Schema validation: Ensures that incoming requests adhere to the expected structure and data types.
#   • Easier parsing: Simplifies the extraction and use of data from incoming requests.
#   • Cleaner field naming: Provides a consistent and clear naming convention for fields (e.g., session_id, business_id, query).
#
# Why it’s important:
#   • It decouples the frontend structure from the backend logic, allowing for independent evolution of each.
#   • If the frontend evolves (e.g., adds new fields like timezone or persona), only this file needs updating to accommodate those changes.