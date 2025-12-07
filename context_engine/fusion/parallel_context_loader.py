# context_engine/fusion/parallel_context_loader.py

import asyncio
import logging
from typing import Optional, Dict, List, Any
from datetime import datetime
from pydantic import BaseModel, Field

from context_engine.memory.session_memory.session_memory_store import SessionMemoryStore
from context_engine.memory.business_memory.business_memory_store import BusinessSummaryStore
from context_engine.models.session import SessionContext

logger = logging.getLogger(__name__)


class PrefetchedContext(BaseModel):
    """Context data that was prefetched based on query analysis."""
    entities: List[str] = Field(default_factory=list, description="Detected entities in the query")
    tool_results: Dict[str, Any] = Field(default_factory=dict, description="Prefetched tool results")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Additional prefetch metadata")


class ParallelLoadResult(BaseModel):
    """Result of parallel context loading with timing and error information."""
    session_context: Optional[SessionContext] = Field(None, description="Loaded session context")
    business_summary: Optional[Dict[str, str]] = Field(None, description="Loaded business summaries")
    prefetched_context: Optional[PrefetchedContext] = Field(None, description="Prefetched context data")
    load_times: Dict[str, float] = Field(default_factory=dict, description="Load time for each source")
    errors: List[str] = Field(default_factory=list, description="Errors encountered during loading")
    
    class Config:
        arbitrary_types_allowed = True


class ContextPrefetcher:
    """
    Predictive context prefetcher that analyzes queries and preloads likely needed data.
    
    This component implements predictive loading by:
    - Detecting entities in user queries (names, dates, products, etc.)
    - Identifying common query patterns (search, analysis, comparison)
    - Prefetching related MCP tool results asynchronously
    - Loading data without blocking the main request flow
    
    The prefetcher uses simple heuristics for entity detection and pattern matching,
    which can be enhanced with NER models or ML-based intent classification in the future.
    """
    
    def __init__(self, mcp_client=None):
        """
        Initialize the context prefetcher.
        
        Args:
            mcp_client: Optional MCP client for prefetching tool results
        """
        self.mcp_client = mcp_client
        
        # Common query patterns that might benefit from prefetching
        self.query_patterns = {
            "search": ["find", "search", "look for", "show me", "get"],
            "analysis": ["analyze", "compare", "trend", "performance", "metrics"],
            "summary": ["summarize", "overview", "summary", "brief"],
            "detail": ["details", "information", "about", "tell me"],
        }
    
    async def prefetch(self, query: str, business_id: str) -> Optional[PrefetchedContext]:
        """
        Analyze query and prefetch likely needed context.
        
        This method performs the following steps:
        1. Detect entities in the query (names, products, dates)
        2. Identify query patterns (search, analysis, etc.)
        3. Optionally prefetch related tool results based on patterns
        4. Return prefetched context without blocking
        
        Args:
            query: User query to analyze
            business_id: Business identifier for context
            
        Returns:
            PrefetchedContext with detected entities and prefetched data, or None if prefetch fails
        """
        try:
            # Detect entities in the query
            entities = self._detect_entities(query)
            
            # Detect query patterns
            patterns = self._detect_patterns(query)
            
            # Prefetch tool results if MCP client is available
            tool_results = {}
            if self.mcp_client and patterns:
                tool_results = await self._prefetch_tool_results(query, entities, patterns, business_id)
            
            return PrefetchedContext(
                entities=entities,
                tool_results=tool_results,
                metadata={
                    "prefetch_timestamp": datetime.utcnow().isoformat(),
                    "detected_patterns": patterns,
                    "entity_count": len(entities)
                }
            )
        except Exception as e:
            logger.warning(f"Prefetch failed: {e}", exc_info=True)
            return None
    
    def _detect_entities(self, query: str) -> List[str]:
        """
        Detect entities in the query using simple heuristics.
        
        This method identifies:
        - Capitalized words (proper nouns, names, products)
        - Date patterns (YYYY-MM-DD, month names)
        - Numeric values (IDs, amounts)
        - Quoted strings (exact matches)
        
        Args:
            query: User query text
            
        Returns:
            List of detected entity strings
        """
        entities = []
        
        # Extract quoted strings (exact match entities)
        import re
        quoted = re.findall(r'"([^"]*)"', query)
        entities.extend(quoted)
        
        # Extract capitalized words (potential proper nouns)
        words = query.split()
        for word in words:
            # Skip common words and short words
            if word and word[0].isupper() and len(word) > 2:
                clean_word = word.strip('.,!?;:')
                if clean_word not in ["The", "This", "That", "What", "When", "Where", "How", "Why"]:
                    entities.append(clean_word)
        
        # Extract date patterns
        date_patterns = [
            r'\d{4}-\d{2}-\d{2}',  # YYYY-MM-DD
            r'\d{1,2}/\d{1,2}/\d{4}',  # MM/DD/YYYY
            r'(January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2}',
        ]
        for pattern in date_patterns:
            dates = re.findall(pattern, query, re.IGNORECASE)
            entities.extend(dates)
        
        # Remove duplicates while preserving order
        seen = set()
        unique_entities = []
        for entity in entities:
            if entity not in seen:
                seen.add(entity)
                unique_entities.append(entity)
        
        return unique_entities
    
    def _detect_patterns(self, query: str) -> List[str]:
        """
        Detect common query patterns in the user query.
        
        Args:
            query: User query text
            
        Returns:
            List of detected pattern names
        """
        query_lower = query.lower()
        detected = []
        
        for pattern_name, keywords in self.query_patterns.items():
            if any(keyword in query_lower for keyword in keywords):
                detected.append(pattern_name)
        
        return detected
    
    async def _prefetch_tool_results(
        self,
        query: str,
        entities: List[str],
        patterns: List[str],
        business_id: str
    ) -> Dict[str, Any]:
        """
        Prefetch MCP tool results based on detected entities and patterns.
        
        This is a placeholder for future implementation. In production, this would:
        - Select relevant tools based on patterns
        - Execute tools with detected entities as parameters
        - Cache results for immediate use
        
        Args:
            query: User query
            entities: Detected entities
            patterns: Detected query patterns
            business_id: Business identifier
            
        Returns:
            Dictionary of prefetched tool results
        """
        # Placeholder - in future, this would actually call MCP tools
        # For now, just return empty dict to avoid blocking
        return {}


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
    
    def __init__(
        self,
        session_store: SessionMemoryStore,
        summary_store: BusinessSummaryStore,
        prefetcher: Optional[ContextPrefetcher] = None,
        timeout: float = 2.0
    ):
        """
        Initialize the parallel context loader.
        
        Args:
            session_store: Store for session memory
            summary_store: Store for business summaries
            prefetcher: Optional prefetcher for predictive loading
            timeout: Timeout in seconds for each load operation (default: 2.0)
        """
        self.session_store = session_store
        self.summary_store = summary_store
        self.prefetcher = prefetcher
        self.timeout = timeout
    
    async def load_all(
        self,
        business_id: str,
        session_id: str,
        query: str,
        data_type: str = "default"
    ) -> ParallelLoadResult:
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
        logger.info(
            f"Starting parallel context loading for business_id={business_id}, "
            f"session_id={session_id}"
        )
        
        # Create tasks for parallel execution
        tasks = {
            "session_memory": self._load_session_memory(business_id, session_id),
            "business_summaries": self._load_business_summaries(business_id, data_type),
        }
        
        # Add prefetch task if prefetcher is available
        if self.prefetcher:
            tasks["prefetch_context"] = self._prefetch_context(query, business_id)
        
        # Execute all tasks in parallel with timeout
        results = {}
        load_times = {}
        errors = []
        
        # Create wrapped tasks with timeout and timing
        async def execute_with_timeout(name: str, task):
            start_time = asyncio.get_event_loop().time()
            try:
                result = await asyncio.wait_for(task, timeout=self.timeout)
                elapsed = asyncio.get_event_loop().time() - start_time
                return name, result, elapsed, None
            except asyncio.TimeoutError:
                error_msg = f"{name} timed out after {self.timeout}s"
                logger.warning(error_msg)
                return name, None, self.timeout, error_msg
            except Exception as e:
                error_msg = f"{name} failed: {str(e)}"
                logger.error(error_msg, exc_info=True)
                elapsed = asyncio.get_event_loop().time() - start_time
                return name, None, elapsed, error_msg
        
        # Execute all tasks concurrently using gather
        task_results = await asyncio.gather(
            *[execute_with_timeout(name, task) for name, task in tasks.items()],
            return_exceptions=False
        )
        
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
            session_context=results.get("session_memory"),
            business_summary=results.get("business_summaries"),
            prefetched_context=results.get("prefetch_context"),
            load_times=load_times,
            errors=errors
        )
    
    async def _load_session_memory(
        self,
        business_id: str,
        session_id: str
    ) -> Optional[SessionContext]:
        """
        Load session memory with timeout.
        
        Args:
            business_id: Business identifier
            session_id: Session identifier
            
        Returns:
            SessionContext if found, None otherwise
        """
        try:
            # Wrap synchronous call in executor for async compatibility
            loop = asyncio.get_event_loop()
            context = await loop.run_in_executor(
                None,
                self.session_store.load_context,
                business_id,
                session_id
            )
            return context
        except Exception as e:
            logger.error(f"Failed to load session memory: {e}", exc_info=True)
            raise
    
    async def _load_business_summaries(
        self,
        business_id: str,
        data_type: str
    ) -> Optional[Dict[str, str]]:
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
            loop = asyncio.get_event_loop()
            summaries = await loop.run_in_executor(
                None,
                self.summary_store.get_summaries,
                business_id,
                data_type
            )
            return summaries if summaries else None
        except Exception as e:
            logger.error(f"Failed to load business summaries: {e}", exc_info=True)
            raise
    
    async def _prefetch_context(
        self,
        query: str,
        business_id: str
    ) -> Optional[PrefetchedContext]:
        """
        Prefetch likely needed context based on query.
        
        Args:
            query: User query to analyze
            business_id: Business identifier
            
        Returns:
            PrefetchedContext if successful, None otherwise
        """
        try:
            if self.prefetcher:
                return await self.prefetcher.prefetch(query, business_id)
            return None
        except Exception as e:
            logger.error(f"Failed to prefetch context: {e}", exc_info=True)
            raise
