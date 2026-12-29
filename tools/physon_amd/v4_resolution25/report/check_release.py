"""Verify file contents before using an offline research package. Standard library only."""
from pathlib import Path
import hashlib
import json

ROOT = Path(__file__).resolve().parent


def check():
    data = json.loads((ROOT/"release.json").read_text(encoding="utf8"))
    for name,expected in data["files"].items():
        path = (ROOT/name).resolve()
        if not path.is_relative_to(ROOT) or not path.is_file():
            raise ValueError("missing or invalid path "+name)
        if hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
            raise ValueError("digest mismatch "+name)
    print("Verified", len(data["files"]),"files",data["model"],data["primary"])


if __name__=="__main__":
    check()
