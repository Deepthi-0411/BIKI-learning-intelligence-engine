"""SQLAlchemy models. Importing this package registers every table on ``Base.metadata``.

Level 2 (adaptive learning) tables live in ``app.models.learning``: concepts, answer_evaluations
and the append-only misconception_events, learning_state_snapshots and recommendations.
"""

from app.models.assessment import AssessmentInteraction
from app.models.base import Base
from app.models.conversation import LearningSession, Message, Student
from app.models.knowledge import ChunkEmbedding, KnowledgeChunk, Source
from app.models.learning import (
    AnswerEvaluation,
    Concept,
    LearningStateSnapshot,
    MisconceptionEvent,
    Recommendation,
)

__all__ = [
    "AnswerEvaluation",
    "AssessmentInteraction",
    "Base",
    "ChunkEmbedding",
    "Concept",
    "KnowledgeChunk",
    "LearningSession",
    "LearningStateSnapshot",
    "Message",
    "MisconceptionEvent",
    "Recommendation",
    "Source",
    "Student",
]
