"""Base exception class for Context Engine."""


class ContextEngineException(Exception):
    """Base exception for all Context Engine errors.
    
    All domain-specific exceptions should inherit from this base class
    to enable consistent error handling throughout the application.
    
    Attributes:
        message: Human-readable error message
        details: Optional dictionary containing additional error context
    """
    
    def __init__(self, message: str, details: dict = None):
        """Initialize the exception.
        
        Args:
            message: Human-readable error message
            details: Optional dictionary containing additional error context
        """
        self.message = message
        self.details = details or {}
        super().__init__(self.message)
    
    def __str__(self) -> str:
        """Return string representation of the exception."""
        if self.details:
            return f"{self.message} | Details: {self.details}"
        return self.message
