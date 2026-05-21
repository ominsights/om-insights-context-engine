"""Reusable deterministic structural markers for grounding checks."""

import re
from typing import Set

from context_engine.cache.response.eligibility import extract_hard_constraints

_MONTHS=(
	"Jan", "January", "Feb", "February", "Mar", "March", "Apr", "April", "May", "Jun", "June",
	"Jul", "July", "Aug", "August", "Sep", "Sept", "September", "Oct", "October", "Nov",
	"November", "Dec", "December",
)
_STATUS_TERMS=(
	"active", "approved", "cancelled", "canceled", "closed", "compliant", "expired", "final",
	"inactive", "non-compliant", "overdue", "paid", "pending", "rejected", "terminated", "unpaid",
)
_ENTITY_SUFFIXES=("Inc", "LLC", "Ltd", "Limited", "Corp", "Corporation", "Company", "Co", "LLP", "LP", "Pvt")
_ENTITY_STOPWORDS={
	"According",
	"Agreement",
	"Article",
	"Based",
	"Clause",
	"Contract",
	"Document",
	"Evidence",
	"Section",
	"Summary",
	"The",
	"This",
}


def extract_grounding_constraints(text: str) -> Set[str]:
	"""Extract deterministic factual markers useful for structural comparisons.

	This intentionally stays lexical and low-latency. It extends the session-cache
	hard constraints with dates, amounts, document references, identifiers, status
	terms, and conservative entity phrases without attempting semantic entailment.
	"""
	if not text:
		return set()

	constraints=set(extract_hard_constraints(text))
	constraints.update(_date_constraints(text))
	constraints.update(_amount_constraints(text))
	constraints.update(_document_reference_constraints(text))
	constraints.update(_identifier_constraints(text))
	constraints.update(_status_constraints(text))
	constraints.update(_entity_constraints(text))
	return {constraint.upper() for constraint in constraints if constraint}


def _date_constraints(text: str) -> Set[str]:
	month_pattern="|".join(_MONTHS)
	values=set(re.findall(r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b", text))
	values.update(re.findall(rf"\b(?:{month_pattern})\s+\d{{1,2}}(?:,\s*)?\d{{4}}\b", text, re.IGNORECASE))
	values.update(re.findall(rf"\b\d{{1,2}}\s+(?:{month_pattern})\s+\d{{4}}\b", text, re.IGNORECASE))
	return values


def _amount_constraints(text: str) -> Set[str]:
	values=set(re.findall(r"(?:\b(?:USD|INR|EUR|GBP|Rs\.?)|₹|\$)\s?\d[\d,]*(?:\.\d+)?(?:\s?(?:k|m|million|lakhs?|crores?))?(?:/-)?", text, re.IGNORECASE))
	values.update(re.findall(r"\b\d[\d,]*(?:\.\d+)?\s?(?:rupees|lakhs?|crores?)\b", text, re.IGNORECASE))
	values.update(re.findall(r"\b\d[\d,]*(?:\.\d+)?\s?%", text, re.IGNORECASE))
	values.update(re.findall(r"\b\d[\d,]*(?:\.\d+)?\s?percent\b", text, re.IGNORECASE))
	return values


def _document_reference_constraints(text: str) -> Set[str]:
	values=set()
	values.update(re.findall(r"\b(?:clause|section|article|schedule|annexure|exhibit|page)\s+[A-Z]?(?:\d+[A-Z]?(?:\.\d+[A-Z]?)*|[A-Z])\b", text, re.IGNORECASE))
	values.update(re.findall(r"\border\s+\d+[A-Z]?\s+rule\s+\d+[A-Z]?\b", text, re.IGNORECASE))
	values.update(re.findall(r"\brule\s+\d+[A-Z]?\b", text, re.IGNORECASE))
	values.update(re.findall(r"\b(?:para|paragraph)\s+\d+(?:\.\d+)?\b", text, re.IGNORECASE))
	values.update(re.findall(r"\b(?:CNR|CIN|GSTIN|PAN|DIN|LLPIN|FIR|CRL|WP|CS|OS|ARB)\s*[-:/]?\s*[A-Z0-9][-A-Z0-9/]{2,}\b", text, re.IGNORECASE))
	values.update(re.findall(r"\b\d{4}\s+SCC\s+\d+\b", text, re.IGNORECASE))
	return values


def _identifier_constraints(text: str) -> Set[str]:
	values=set()
	values.update(re.findall(r"\b(?:doc|document|project|matter|case|file|order|invoice|agreement)[-_:#\s]+[A-Z0-9][A-Z0-9._/-]{2,}\b", text, re.IGNORECASE))
	values.update(re.findall(r"\b[A-Z]{2,}[-_/]\d{2,}[A-Z0-9._/-]*\b", text))
	return values


def _status_constraints(text: str) -> Set[str]:
	lower=text.lower()
	return {term for term in _STATUS_TERMS if re.search(rf"\b{re.escape(term)}\b", lower)}


def _entity_constraints(text: str) -> Set[str]:
	values=set()
	suffix_pattern="|".join(_ENTITY_SUFFIXES)
	values.update(re.findall(rf"\b[A-Z][A-Za-z&.\-]*(?:\s+[A-Z][A-Za-z&.\-]*)*\s+(?:{suffix_pattern})\.?\b", text))
	values.update(
		phrase.strip()
		for phrase in re.findall(r"\b[A-Z][a-z][A-Za-z&.\-]*(?:\s+[A-Z][a-z][A-Za-z&.\-]*){1,4}\b", text)
		if phrase.split()[0] not in _ENTITY_STOPWORDS
	)
	return values
