
from .model import DataEntry, DataTree, PracticeConfig
from pathlib import Path


from pathlib import Path
import json


class FileDataEntry(DataEntry): 
    def name(self) -> str:
        return "Default ASR example"
         
    def text(self) -> list[str]:
        with open(EXAMPLE_ENTRY_DIR / "asr_en.json") as f:
            return json.load(f)["transcript"]
         
    def audio(self) -> Path | bytes:
        return Path(EXAMPLE_ENTRY_DIR / "asr_en.wav")
    

class FileDataTree(DataTree): 
    def __init__(self, directory: Path):
        # We search, directories become a tree.
        # Files with .{wav,mp3} + .json become data entries.
        pass
    
    def children(self) -> list["DataTree"]:
        return []

    def entries(self) -> list[DataEntry]:
        return [OurDataEntry()]
        
    def name(self) -> str:
        return 'The One And only DataTree'
