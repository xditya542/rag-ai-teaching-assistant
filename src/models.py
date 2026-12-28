"""PPT ke class diagram wali classes, code mein.

LectureVideo, TranscriptSegment, EmbeddingRecord, StudentQuestion,
RetrievedChunk, GeneratedAnswer aur SourceReference - yehi classes
presentation ke structural view mein dikhai gayi hain.
"""

from dataclasses import dataclass, field


@dataclass
class LectureVideo:
    video_id: str
    title: str
    file_path: str = ""


@dataclass
class TranscriptSegment:
    segment_id: str
    start_time: float
    end_time: float
    text: str


@dataclass
class EmbeddingRecord:
    segment_id: str
    vector: list


@dataclass
class StudentQuestion:
    question_id: str
    text: str
    language: str = "Hinglish"


@dataclass
class SourceReference:
    video_id: str
    title: str
    timestamp: str
    url: str = ""


@dataclass
class RetrievedChunk:
    segment_id: str
    text: str
    score: float
    source: SourceReference


@dataclass
class GeneratedAnswer:
    text: str
    references: list = field(default_factory=list)
