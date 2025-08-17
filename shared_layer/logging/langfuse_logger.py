import os
import traceback
from typing import Any, Dict, Optional
from langfuse import Langfuse

# Singleton Langfuse client
langfuse = Langfuse(
  secret_key="sk-lf-2604570e-9836-4e71-a480-aceb1d36e21e",
  public_key="pk-lf-a542ae02-9dba-4a3a-9acb-41d807fe4d5f",
  host="https://us.cloud.langfuse.com"
)

# --- Pricing Map (example for Bedrock models, update as needed) ---
MODEL_PRICING = {
    # Format: model_id: {"input": $ per 1k tokens, "output": $ per 1k tokens}
    "anthropic.claude-3-sonnet-20240229-v1:0": {"input": 0.003, "output": 0.015},
    "anthropic.claude-3-haiku-20240307-v1:0": {"input": 0.00025, "output": 0.00125},
    "anthropic.claude-3-opus-20240229-v1:0": {"input": 0.015, "output": 0.075},
    # add more models as needed
}


class LangfuseLogger:
    """
    Utility wrapper for Langfuse observability.
    Provides standardized logging for traces, steps, tokens, cost, and errors.
    """

    @staticmethod
    def start_trace(name: str, input_text: str, metadata: Optional[Dict[str, Any]] = None):
        """Start a new trace for an OmniInsights query."""
        try:
            trace = langfuse.start_as_current_span(
                name=name,
                input=input_text,
                metadata=metadata or {}
            )
            return trace
        except Exception as e:
            print(f"[Langfuse] Failed to start trace {name}: {e}")
            return None

    @staticmethod
    def log_step(trace, name: str, input_data: Any, output_data: Any,
                 metadata: Optional[Dict[str, Any]] = None):
        """Log a step inside an existing trace (e.g., retriever, LLM call)."""
        try:
            trace.span(
                name=name,
                input=input_data,
                output=output_data,
                metadata=metadata or {}
            )
        except Exception as e:
            print(f"[Langfuse] Failed to log step {name}: {e}")

    @staticmethod
    def log_llm_call(trace, model_id: str, input_text: str, output_text: str,
                     input_tokens: int, output_tokens: int,
                     metadata: Optional[Dict[str, Any]] = None):
        """
        Log an LLM call with token usage and estimated cost.
        """
        try:
            pricing = MODEL_PRICING.get(model_id, {"input": 0, "output": 0})
            cost = (
                (input_tokens / 1000) * pricing["input"] +
                (output_tokens / 1000) * pricing["output"]
            )

            trace.span(
                name="llm_call",
                input=input_text,
                output=output_text,
                metadata={
                    "model_id": model_id,
                    "input_tokens": input_tokens,
                    "output_tokens": output_tokens,
                    "cost_usd": round(cost, 6),
                    **(metadata or {})
                }
            )
        except Exception as e:
            print(f"[Langfuse] Failed to log LLM call: {e}")

    @staticmethod
    def end_trace(trace, output_text: str, metadata: Optional[Dict[str, Any]] = None):
        """Finalize a trace with output (LLM answer)."""
        try:
            trace.update(
                output=output_text,
                metadata=metadata or {}
            )
        except Exception as e:
            print(f"[Langfuse] Failed to end trace: {e}")

    @staticmethod
    def log_error(trace, error: Exception, step_name: str = "error"):
        """Log an error inside a trace with full stacktrace."""
        try:
            trace.span(
                name=step_name,
                output="error",
                metadata={
                    "error_message": str(error),
                    "stacktrace": traceback.format_exc()
                }
            )
        except Exception as e:
            print(f"[Langfuse] Failed to log error: {e}")