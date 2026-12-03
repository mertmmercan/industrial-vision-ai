"""Guard against "Trojan Source" style invisible / bidirectional characters in the repository."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SUFFIXES = {".py", ".yaml", ".yml", ".toml", ".md", ".txt", ".cfg", ".ini"}
SKIP_DIRS = {".venv", "venv", ".git", "datasets", "models", "data", "__pycache__"}
FORBIDDEN = (set(range(0x200B, 0x2010)) | set(range(0x202A, 0x202F))
             | set(range(0x2060, 0x206A)) | {0xFEFF})


def test_no_invisible_or_bidi_characters():
    offenders = []
    for path in ROOT.rglob("*"):
        if path.suffix not in SUFFIXES or not path.is_file() or SKIP_DIRS & set(path.relative_to(ROOT).parts):
            continue
        for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if any(ord(c) in FORBIDDEN or (ord(c) < 32 and c != "\t") for c in line):
                offenders.append(f"{path.relative_to(ROOT)}:{n}")
    assert not offenders, offenders
