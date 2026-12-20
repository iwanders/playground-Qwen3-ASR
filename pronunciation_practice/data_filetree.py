
from .model import DataEntry, DataTree, PracticeConfig
from pathlib import Path


import json


class FileDataEntry(DataEntry):
    def __init__(self, transcript_path: Path, audio_path: Path):
        self._audio_path = audio_path
        with open(transcript_path) as f:
            self._transcript = json.load(f)["transcript"]
        
    def name(self) -> str:
        return self._audio_path.stem
         
    def text(self) -> list[str]:
        return [self._transcript]
         
    def audio(self) -> Path | bytes:
        return self._audio_path
    

class FileDataTree(DataTree): 
    def __init__(self, directory: Path, name: str | None=None):
        directory = directory.absolute().resolve() 
        self._children : list[FileDataTree] = []
        self._entries : list[DataEntry] = []
        if name is None:
            self._name = directory.stem
        else:
            self._name = name
        # We search, directories become a tree.
        # Files with .{wav,mp3} + .json become data entries.
        for dir_member in directory.iterdir():
            if dir_member.name.startswith("."):
                continue

            if dir_member.is_dir():
                self._children.append(FileDataTree(directory / dir_member))

            if dir_member.is_file():
                filename = directory / dir_member
                transcript_file = Path( directory / (dir_member.name.rsplit(".")[0] + ".json"))
                if (dir_member.name.endswith(".wav") or dir_member.name.endswith(".mp3")) and transcript_file.is_file():
                    #print("found plausible entry")
                    file_path =  filename
                    #print(f"  File: {file_path}")
                    self._entries.append(FileDataEntry(transcript_path=transcript_file, audio_path=filename))
        # Call a prune to discard directories without entries.
        self._prune()
        # Sort by name.
        self._children.sort(key=lambda x: x.name())
        self._entries.sort(key=lambda x: x.name())
        

    def _prune(self) -> bool:
        # Recursively remove all children elements that have no members.
        # Children can only be removed if both their children and entries lists are empty.
        children_delete = set()
        for c in self._children:
            if c._prune():
                children_delete.add(c)
        self._children = [c for c in self._children if c not in children_delete]
        return self._entries == [] and self._children == []
        

    
    def children(self) -> list["DataTree"]:
        return self._children

    def entries(self) -> list[DataEntry]:
        return self._entries
        
    def name(self) -> str:
        return self._name


    def rtree(self, indent=0):
        for z in self.children():
            print(" " * (indent) + z.name() + ":")
            z.rtree(indent+1)
        for e in self.entries():
            print(" " * indent + f"{e.name()} : {e.audio().name}")


if __name__ == "__main__":
    import sys
    
    t = FileDataTree(Path(sys.argv[1]))
    t.rtree()
