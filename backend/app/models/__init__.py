"""SQLAlchemy models. Importing this package registers every Level 1 table on ``Base.metadata``.

Level 2 tables (concepts, answer_evaluations, misconception_observations,
learning_state_snapshots, recommendations) are designed in TECHNICAL_ARCHITECTURE.md §7
but intentionally not created yet.
"""

from app.models.assessment import AssessmentInteraction
from app.models.base import Base
from app.models.conversation import LearningSession, Message, Student
from app.models.knowledge import ChunkEmbedding, KnowledgeChunk, Source

__all__ = [
    "AssessmentInteraction",
    "Base",
    "ChunkEmbedding",
    "KnowledgeChunk",
    "LearningSession",
    "Message",
    "Source",
    "Student",
]
