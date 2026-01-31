"""
Business Context Model
======================

Represents the business context for tool filtering and access control.
"""

from dataclasses import dataclass
from typing import Dict


@dataclass
class BusinessContext:
    """Business context for tool filtering."""
    business_id: str
    domain: str = "all"  # legal, ca, consulting, healthcare
    tier: str = "free"   # free, pro, enterprise
    
    def to_dict(self) -> Dict[str, str]:
        return {
            "business_id": self.business_id,
            "domain": self.domain,
            "tier": self.tier
        }
