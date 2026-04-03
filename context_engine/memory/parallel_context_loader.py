# context_engine/memory/parallel_context_loader.py
"""
Parallel context loader for concurrent data fetching.

Loads business summaries (and future context sources) in parallel
with configurable timeouts for graceful degradation.
"""
import asyncio
from typing import Optional, Dict, List, Any

from context_engine.core.interfaces import ParallelLoaderProtocol
from context_engine.memory.business_memory.business_memory_store import BusinessSummaryStore
from context_engine.models.context_loading import ParallelLoadResult
from shared_layer.logging import StructuredLogger

logger = StructuredLogger.get_logger("parallel-loader")


class ParallelContextLoader(ParallelLoaderProtocol):
    """
    Loads context sources in parallel to reduce latency.

    Currently loads:
    - Business summaries (long-term AI-generated context from MongoDB)

    The parallel execution framework supports adding more sources
    (e.g., business profile, knowledge base) by adding tasks to load_all().
    """

    def __init__(self, summary_store: BusinessSummaryStore, timeout: float = 2.0):
        """
        Initialize the parallel context loader.

        Args:
            summary_store: Store for business summaries
            timeout: Timeout in seconds for each load operation (default: 2.0)
        """
        self.summary_store = summary_store
        self.timeout = timeout

    async def load_all(self, business_id: str, session_id: str,
                       data_type: str = "default") -> ParallelLoadResult:
        """
        Load all context sources in parallel.

        Operations that timeout or fail are logged but don't block
        the overall loading process (graceful degradation).

        Args:
            business_id: Business identifier
            session_id: Session identifier
            data_type: Data type for business summaries (default: "default")

        Returns:
            ParallelLoadResult containing loaded data, timing info, and any errors
        """
        logger.info(
            f"Starting parallel context loading for business_id={business_id}, "
            f"session_id={session_id}"
        )

        tasks = {
            "business_summaries": self._load_business_summaries(business_id, data_type),
        }

        results = {}
        load_times = {}
        errors = []

        task_results = await asyncio.gather(
            *[self._execute_with_timeout(name, task) for name, task in tasks.items()],
            return_exceptions=False,
        )

        for name, result, elapsed, error in task_results:
            results[name] = result
            load_times[name] = elapsed
            if error:
                errors.append(error)
            else:
                logger.info(f"Loaded {name} in {elapsed:.3f}s")

        return ParallelLoadResult(
            business_summary=results.get("business_summaries") or {},
            load_times=load_times,
            errors=errors,
        )

    async def _execute_with_timeout(self, name: str, coro):
        """Execute a coroutine with timeout and timing."""
        loop = asyncio.get_running_loop()
        start_time = loop.time()
        task = asyncio.create_task(coro)

        try:
            result = await asyncio.wait_for(task, timeout=self.timeout)
            elapsed = loop.time() - start_time
            return name, result, elapsed, None

        except asyncio.TimeoutError:
            task.cancel()
            logger.warning(f"{name} timed out after {self.timeout}s")
            return name, None, self.timeout, f"{name} timed out after {self.timeout}s"

        except Exception as e:
            task.cancel()
            elapsed = loop.time() - start_time
            logger.error(f"{name} failed: {e}", exc_info=True)
            return name, None, elapsed, f"{name} failed: {str(e)}"

    async def _load_business_summaries(self, business_id: str, data_type: str) -> Optional[Dict[str, str]]:
        """
        Load business summaries from MongoDB.

        Args:
            business_id: Business identifier
            data_type: Type of data to load summaries for

        Returns:
            Dictionary of summaries if found, None otherwise
        """
        try:
            return await asyncio.to_thread(
                self.summary_store.get_summaries, business_id, data_type
            )
        except Exception as e:
            logger.error(f"Failed to load business summaries: {e}", exc_info=True)
            raise
