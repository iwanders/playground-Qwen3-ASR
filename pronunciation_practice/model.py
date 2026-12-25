

from pydantic import BaseModel
from abc import ABC, abstractmethod
from pathlib import Path

class DataEntry(ABC):
    @abstractmethod
    def name(self) -> str:
        """
            Then name of this entry, use in the path and label name.
        """
        pass
        
    @abstractmethod
    def text(self) -> list[str]:
        """
            Text lines to display for this entry.
        """
        pass

        
    @abstractmethod
    def token_text(self) -> str:
        """
            The text to tokenize and be the expected ASR value.
        """
        pass

    @abstractmethod
    def audio_path(self) -> Path:
        """
            Path to this audio, this should be a unique path and will be used as a cache key.
        """
        pass
    
class DataTree(ABC):
    @abstractmethod
    def children(self) -> list["DataTree"]:
        pass

    @abstractmethod
    def entries(self) -> list[DataEntry]:
        pass
        
    @abstractmethod
    def name(self) -> str:
        pass



class PracticeConfig(BaseModel):
    skip_tokens: list[int] = []
    language: str
    language_asr: str | None = None
