"""Package this study and the small, explicit subset of FT22 needed in a clean process."""
import ast
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]


def digest(data):
    return hashlib.sha256(data).hexdigest()


def extract(path, symbols, imports):
    text = path.read_text(encoding="utf8")
    pieces = [ast.get_source_segment(text, item) for item in ast.parse(text).body
              if isinstance(item, (ast.FunctionDef, ast.ClassDef)) and item.name in symbols]
    assert len(pieces) == len(symbols)
    return (imports + "\n\n" + "\n\n".join(pieces) + "\n").encode()


def sources():
    paths = [p for p in HERE.iterdir() if p.suffix in (".py", ".sh") and
             p.name not in {"stage25.py", "verify25.py", "browser25.py", "archive25.py"}]
    paths += [HERE.parent / "v4_continuity" / name for name in
              ("common.py", "scenes.py", "memory22.py", "refine22.py")]
    paths += [REPO / "docs" / doc for doc in ("FT25-protocol.md","FT25-design.md")]
    data = {p.name:p.read_bytes().replace(b"\r\n", b"\n") for p in paths}
    data["generators.py"] = extract(HERE.parent / "v4_field/families.py", {"heterogeneity", "flexure"},
                                    "import numpy as np\nfrom bodies10 import rotation")
    data["trainer_step.py"] = extract(HERE.parent / "v3_p2/training.py", {"Step"}, "import torch, numpy as np")
    hashes = {k:digest(v) for k, v in sorted(data.items())}
    data["sources.json"] = (json.dumps(hashes, sort_keys=True, indent=2) + "\n").encode()
    return data


def pack(directory):
    files = sources()
    tag = digest(files["sources.json"])[:16]
    output = directory / (tag + ".tar.gz")
    if not output.exists():
        with tarfile.open(output, "x:gz") as tar:
            for k, body in sorted(files.items()):
                info = tarfile.TarInfo(k)
                info.size = len(body)
                tar.addfile(info, io.BytesIO(body))
    print(tag, digest(output.read_bytes()))


if __name__ == "__main__":
    pack(Path(sys.argv[1]))
