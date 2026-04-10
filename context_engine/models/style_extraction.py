# context_engine/models/style_extraction.py
"""Pydantic models for the style extraction endpoint."""

from pydantic import BaseModel, Field


class StyleExtractionRequest(BaseModel):
	"""Request body for the extract-style endpoint."""
	document_text: str = Field(
		...,
		min_length=100,
		max_length=50000,
		description="Document text to analyze for style extraction",
	)
	document_title: str = Field(
		default="Uploaded Document",
		max_length=200,
		description="Title of the source document",
	)
