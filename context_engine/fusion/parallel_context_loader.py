# context_engine/fusion/parallel_context_loader.py

import asyncio
import logging
from typing import Optional, Dict, List, Any
from datetime import datetime
from pydantic import BaseModel, Field

from context_engine.memory.memory_coordinator import MemoryCoordinator
from context_engine.memory.session_memory.session_memory_store import SessionMemoryStore
from context_engine.memory.business_memory.business_memory_store import BusinessSummaryStore
from context_engine.models.session import SessionContext
from context_engine.resources.resource_loader import ResourceLoader

logger = logging.getLogger(__name__)


class ParallelLoadResult(BaseModel):
    """Result of parallel context loading with timing and error information."""
    business_summary: Optional[Dict[str, str]] = Field(None, description="Loaded business summaries")
    business_resources: List[Dict[str, Any]] = Field(default_factory=list)
    load_times: Dict[str, float] = Field(default_factory=dict, description="Load time for each source")
    errors: List[str] = Field(default_factory=list, description="Errors encountered during loading")

    class Config:
        arbitrary_types_allowed = True


class ParallelContextLoader:
    """
    Loads multiple context sources in parallel to reduce latency.

    This loader implements concurrent loading of:
    - Session memory (conversation history)
    - Business summaries (long-term context)
    - Prefetched data (predictive loading)

    All operations are performed asynchronously with configurable timeouts
    to prevent slow operations from blocking the request.
    """

    def __init__(self, session_memory_store: SessionMemoryStore, summary_store: BusinessSummaryStore,resource_loader: ResourceLoader, timeout: float = 2.0):
        """
        Initialize the parallel context loader.

        Args:
            session_memory_store: Store for session memory
            summary_store: Store for business summaries
            prefetcher: Optional prefetcher for predictive loading
            timeout: Timeout in seconds for each load operation (default: 2.0)
        """
        self.session_memory_store = session_memory_store
        self.summary_store = summary_store
        self.resource_loader= resource_loader
        self.timeout = timeout

    async def load_all(self, business_id: str, session_id: str,
                       data_type: str = "default") -> ParallelLoadResult:
        """
        Load session memory, summaries, and prefetched data in parallel.

        This method executes all load operations concurrently and returns
        results as they complete. Operations that timeout or fail are logged
        but don't block the overall loading process.

        Args:
            business_id: Business identifier
            session_id: Session identifier
            query: User query for prefetch analysis
            data_type: Data type for business summaries (default: "default")

        Returns:
            ParallelLoadResult containing loaded data, timing info, and any errors
        """
        logger.info(f"Starting parallel context loading for business_id={business_id}, "
                    f"session_id={session_id}")

        # Create tasks for parallel execution
        tasks = {
                 "business_summaries": self._load_business_summaries(business_id, data_type),
                 "business_resources": self._load_business_resources(business_id)}

        # Execute all tasks in parallel with timeout
        results = {}
        load_times = {}
        errors = []

        # Execute all tasks concurrently using gather
        task_results = await asyncio.gather(*[self.execute_with_timeout(name, task) for name, task in tasks.items()],
                                            return_exceptions=False)

        # Process results
        for name, result, elapsed, error in task_results:
            results[name] = result
            load_times[name] = elapsed
            if error:
                errors.append(error)
            else:
                logger.info(f"Loaded {name} in {elapsed:.3f}s")

        # Build result object
        return ParallelLoadResult(
                                  business_summary=results.get("business_summaries") or {},
                                  business_resources=results.get("business_resources") or [],
                                  load_times=load_times,
                                  errors=errors)

    # Create wrapped tasks with timeout and timing
    async def execute_with_timeout(self, name: str, coro):
        loop = asyncio.get_running_loop()
        start_time = loop.time()
        task = asyncio.create_task(coro)  # ✅ convert coroutine → Task

        try:
            result = await asyncio.wait_for(task, timeout=self.timeout)
            elapsed = loop.time() - start_time
            return name, result, elapsed, None

        except asyncio.TimeoutError:
            task.cancel()  # ✅ now valid
            logger.warning(f"{name} timed out after {self.timeout}s")
            return name, None, self.timeout, f"{name} timed out after {self.timeout}s"

        except Exception as e:
            task.cancel()
            elapsed = loop.time() - start_time
            logger.error(f"{name} failed: {e}", exc_info=True)
            return name, None, elapsed, f"{name} failed: {str(e)}"


    async def _load_business_summaries(self, business_id: str, data_type: str) -> Optional[Dict[str, str]]:
        """
        Load business summaries with timeout.

        Args:
            business_id: Business identifier
            data_type: Type of data to load summaries for

        Returns:
            Dictionary of summaries if found, None otherwise
        """
        try:
            # Wrap synchronous call in executor for async compatibility
            return await asyncio.to_thread(self.summary_store.get_summaries, business_id, data_type)
        except Exception as e:
            logger.error(f"Failed to load business summaries: {e}", exc_info=True)
            raise

    async def _load_business_resources(self, business_id: str) -> Optional[Dict[str, str]]:
        """
        Load static resources for business with timeout.

        Args:
            business_id: Business identifier
            data_type: Type of data to load summaries for

        Returns:
            Dictionary of resources if found, None otherwise
        """
        try:
            # Wrap synchronous call in executor for async compatibility
            return await asyncio.to_thread(self.resource_loader.load_resources, business_id)
        except Exception as e:
            logger.error(f"Failed to load business summaries: {e}", exc_info=True)
            raise


