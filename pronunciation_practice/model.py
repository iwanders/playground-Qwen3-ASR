

from pydantic import BaseModel
from abc import ABC, abstractmethod
from pathlib import Path

class DataEntry(ABC):
    @abstractmethod
    def name(self) -> str:
        pass
        
    @abstractmethod
    def text(self) -> list[str]:
        pass
        
    @abstractmethod
    def audio(self) -> Path | bytes:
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
