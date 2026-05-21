"""Observe-only post-turn learning domain.

CE may emit bounded learning candidates after a response. Business Service owns
storage, review, dedupe, and any future promotion into governed product state.
"""

from context_engine.learning.post_turn_learning_hook import PostTurnLearningHook

__all__ = ["PostTurnLearningHook"]
