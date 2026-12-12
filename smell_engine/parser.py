"""Novel-scale manuscript parser for .md, .txt, and multi-file chapter folders.

Produces deterministic Chapter -> Scene -> Paragraph structures with exact
character offsets and line numbers so verified rewrites can be patched back into
source files without disturbing headings, frontmatter, code blocks, or dividers.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from .nlp_utils import estimate_dialogue_ratio

CHAPTER_HEADING_RE = re.compile(
    r"^(?:#{1,2}\s+.+|(?:chapter|part|book|prologue|epilogue|interlude|act)\b[^\n]{0,90})$",
    re.IGNORECASE,
)
SCENE_BREAK_RE = re.compile(
    r"^(?:#{3,6}\s+.+|(?:\*\s*){3,}|(?:-\s*){3,}|(?:~\s*){3,}|(?:=\s*){3,}|(?:•\s*){3,})$"
)
MD_HEADING_RE = re.compile(r"^#{1,6}\s+")
FENCE_RE = re.compile(r"^(`{3,}|~{3,})")


@dataclass
class Paragraph:
    id: str
    chapter_id: str
    scene_id: str
    index_in_scene: int
    index_global: int
    file_path: str
    char_start: int
    char_end: int
    line_start: int
    line_end: int
    text: str
    word_count: int
    content_hash: str
    is_dialogue_heavy: bool = False


@dataclass
class Scene:
    id: str
    chapter_id: str
    title: str
    file_path: str
    paragraphs: list[Paragraph] = field(default_factory=list)

    @property
    def word_count(self) -> int:
        return sum(p.word_count for p in self.paragraphs)


@dataclass
class Chapter:
    id: str
    index: int
    title: str
    file_path: str
    scenes: list[Scene] = field(default_factory=list)

    @property
    def paragraphs(self) -> list[Paragraph]:
        return [p for s in self.scenes for p in s.paragraphs]

    @property
    def word_count(self) -> int:
        return sum(s.word_count for s in self.scenes)


@dataclass
class Manuscript:
    root_path: str
    files: list[str]
    chapters: list[Chapter]

    @property
    def scenes(self) -> list[Scene]:
        return [s for ch in self.chapters for s in ch.scenes]

    @property
    def paragraphs(self) -> list[Paragraph]:
        return [p for ch in self.chapters for s in ch.scenes for p in s.paragraphs]

    @property
    def word_count(self) -> int:
        return sum(ch.word_count for ch in self.chapters)

    def paragraph_map(self) -> dict[str, Paragraph]:
        return {p.id: p for p in self.paragraphs}


def _natural_key(path: Path) -> list[int | str]:
    parts = re.split(r"(\d+)", path.name.lower())
    return [int(x) if x.isdigit() else x for x in parts]


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def _dialogue_ratio(text: str) -> float:
    quoted = re.findall(r'["“][^"”\n]+["”]', text)
    if not quoted:
        return 0.0
    q_words = sum(len(q.split()) for q in quoted)
    total = max(len(text.split()), 1)
    return q_words / total


def discover_files(target: Path) -> list[Path]:
    """Discover readable .md/.txt manuscript files in natural chapter/reading order.

    First-class support for structured novel workspaces: if `target` contains
    `notes/presented-order.json` + `drafts/` (or `manuscript/*.md`), automatically
    resolves canonical source files in true reading order instead of mixing notes,
    character sheets, and compiled `full-manuscript.md`.
    """
    if target.is_file():
        return [target]
    if not target.is_dir():
        raise FileNotFoundError(f"Manuscript path not found: {target}")

    # Structured novel project directory support (e.g. ~/novel/novel1)
    pres_order = target / "notes" / "presented-order.json"
    drafts_dir = target / "drafts"
    if pres_order.exists() and drafts_dir.is_dir():
        try:
            pdata = json.loads(pres_order.read_text(encoding="utf-8"))
            entries = pdata if isinstance(pdata, list) else pdata.get("scenes", pdata.get("order", []))
            ordered_files: list[Path] = []
            seen_paths: set[Path] = set()
            for entry in entries:
                fname = entry if isinstance(entry, str) else (entry.get("file") or entry.get("draft") or entry.get("path") or "")
                if not fname:
                    continue
                cand = (target / fname) if (target / fname).exists() else (drafts_dir / Path(fname).name)
                if cand.is_file() and cand not in seen_paths:
                    ordered_files.append(cand)
                    seen_paths.add(cand)
            if ordered_files:
                return ordered_files
        except Exception:
            pass

    found: list[Path] = []
    skip_dirs = {
        "_to_delete", "parked", "archive", "archived", "backup", "backups",
        "node_modules", "__pycache__", "notes", "characters", "outline", "pitch",
        "data", "panel-excerpts", "panel-out", "panel-send", "fidelity-packets", "fidelity-out",
    }
    for p in target.rglob("*"):
        if not p.is_file():
            continue
        # Skip hidden/underscore dirs/files (like .ai-smell, .git, _to_delete) and parked/backup dirs
        rel_parts = p.relative_to(target).parts
        if any(part.startswith(".") or part.startswith("_") or part.lower() in skip_dirs for part in rel_parts[:-1]):
            continue
        if p.name.startswith(".") or p.name.startswith("_"):
            continue
        if p.suffix.lower() not in {".md", ".txt"}:
            continue
        if p.name.endswith(".bak") or "smell-report" in p.name.lower():
            continue
        found.append(p)

    # Sort by directory path then natural filename
    found.sort(key=lambda p: ([s.lower() for s in p.parent.parts], _natural_key(p)))
    if not found:
        raise FileNotFoundError(f"No .md or .txt files found under {target}")
    return found


def _extract_blocks(text: str) -> list[tuple[str, int, int, int, int, str]]:
    """Split file text into typed blocks with exact char & line offsets.

    Returns list of (kind, char_start, char_end, line_start, line_end, block_text)
    where kind is one of: 'chapter_heading', 'scene_break', 'prose', 'skip'.
    """
    lines = text.splitlines(keepends=True)
    blocks: list[tuple[str, int, int, int, int, str]] = []

    i = 0
    offset = 0
    n = len(lines)

    # Skip YAML frontmatter at top of file
    if n >= 2 and lines[0].strip() == "---":
        fm_end = None
        scan_offset = len(lines[0])
        for j in range(1, n):
            scan_offset += len(lines[j])
            if lines[j].strip() in {"---", "..."}:
                fm_end = j
                break
        if fm_end is not None:
            i = fm_end + 1
            offset = scan_offset

    in_fence = False
    fence_char = ""
    buf_lines: list[str] = []
    buf_char_start = 0
    buf_line_start = 0

    def flush_prose(end_offset: int, end_line: int) -> None:
        if not buf_lines:
            return
        raw = "".join(buf_lines)
        # Trim trailing newline(s) from the tracked span so replacement stays clean
        trimmed = raw.rstrip("\r\n")
        if trimmed.strip():
            blocks.append((
                "prose",
                buf_char_start,
                buf_char_start + len(trimmed),
                buf_line_start,
                end_line,
                trimmed,
            ))
        buf_lines.clear()

    while i < n:
        line = lines[i]
        stripped = line.strip()
        line_num = i + 1
        line_len = len(line)

        if in_fence:
            if stripped.startswith(fence_char):
                in_fence = False
                fence_char = ""
            offset += line_len
            i += 1
            continue

        fence_m = FENCE_RE.match(stripped)
        if fence_m:
            flush_prose(offset, line_num - 1)
            in_fence = True
            fence_char = fence_m.group(1)[0] * 3
            offset += line_len
            i += 1
            continue

        if not stripped:
            flush_prose(offset, line_num - 1)
            offset += line_len
            i += 1
            continue

        # Check chapter heading or scene break only when not mid-paragraph
        if not buf_lines:
            if CHAPTER_HEADING_RE.match(stripped) and len(stripped) <= 120:
                blocks.append((
                    "chapter_heading",
                    offset,
                    offset + len(line.rstrip("\r\n")),
                    line_num,
                    line_num,
                    stripped.lstrip("#").strip(),
                ))
                offset += line_len
                i += 1
                continue
            if SCENE_BREAK_RE.match(stripped):
                title = stripped.lstrip("#").strip() if stripped.startswith("#") else ""
                blocks.append((
                    "scene_break",
                    offset,
                    offset + len(line.rstrip("\r\n")),
                    line_num,
                    line_num,
                    title,
                ))
                offset += line_len
                i += 1
                continue
            # Skip standalone markdown tables / HTML comments / pure image links
            if stripped.startswith("<!--") or stripped.startswith("![") or stripped.startswith("|---"):
                offset += line_len
                i += 1
                continue
            buf_char_start = offset
            buf_line_start = line_num

        buf_lines.append(line)
        offset += line_len
        i += 1

    flush_prose(offset, n)
    return blocks


def parse_manuscript(target: str | Path) -> Manuscript:
    """Parse a single text/markdown manuscript or a directory of chapter files."""
    target_path = Path(target).expanduser().resolve()
    files = discover_files(target_path)

    chapters: list[Chapter] = []
    global_para_idx = 0

    for file_path in files:
        raw_text = file_path.read_text(encoding="utf-8", errors="replace")
        blocks = _extract_blocks(raw_text)
        if not blocks:
            continue

        # Does this file contain explicit chapter headings?
        has_chapter_headings = any(b[0] == "chapter_heading" for b in blocks)

        current_chapter: Chapter | None = None
        current_scene: Scene | None = None

        def start_chapter(title: str) -> Chapter:
            ch_idx = len(chapters) + 1
            ch_id = f"ch{ch_idx:02d}"
            ch = Chapter(id=ch_id, index=ch_idx, title=title, file_path=str(file_path))
            chapters.append(ch)
            return ch

        def start_scene(ch: Chapter, title: str = "") -> Scene:
            sc_idx = len(ch.scenes) + 1
            sc_id = f"{ch.id}:s{sc_idx:02d}"
            sc = Scene(
                id=sc_id,
                chapter_id=ch.id,
                title=title or f"Scene {sc_idx}",
                file_path=str(file_path),
            )
            ch.scenes.append(sc)
            return sc

        if not has_chapter_headings or blocks[0][0] != "chapter_heading":
            default_title = file_path.stem.replace("_", " ").replace("-", " ").strip()
            current_chapter = start_chapter(default_title)
            current_scene = start_scene(current_chapter)

        for kind, c_start, c_end, l_start, l_end, content in blocks:
            if kind == "chapter_heading":
                # If the initial default chapter has zero prose, replace its title cleanly
                if current_chapter and not current_chapter.paragraphs and current_chapter.file_path == str(file_path):
                    current_chapter.title = content
                    if not current_chapter.scenes:
                        current_scene = start_scene(current_chapter)
                else:
                    current_chapter = start_chapter(content)
                    current_scene = start_scene(current_chapter)
            elif kind == "scene_break":
                if current_chapter is None:
                    current_chapter = start_chapter(file_path.stem)
                # Avoid creating empty scene before any prose
                if current_scene and current_scene.paragraphs:
                    current_scene = start_scene(current_chapter, title=content)
                elif current_scene and content:
                    current_scene.title = content
            elif kind == "prose":
                if current_chapter is None:
                    current_chapter = start_chapter(file_path.stem)
                if current_scene is None:
                    current_scene = start_scene(current_chapter)
                global_para_idx += 1
                p_idx = len(current_scene.paragraphs) + 1
                p_id = f"{current_scene.id}:p{p_idx:03d}"
                wc = len(content.split())
                para = Paragraph(
                    id=p_id,
                    chapter_id=current_chapter.id,
                    scene_id=current_scene.id,
                    index_in_scene=p_idx,
                    index_global=global_para_idx,
                    file_path=str(file_path),
                    char_start=c_start,
                    char_end=c_end,
                    line_start=l_start,
                    line_end=l_end,
                    text=content,
                    word_count=wc,
                    content_hash=_sha256(content),
                    is_dialogue_heavy=estimate_dialogue_ratio(content) >= 0.45,
                )
                current_scene.paragraphs.append(para)

    # Prune empty scenes/chapters
    for ch in chapters:
        ch.scenes = [s for s in ch.scenes if s.paragraphs]
    chapters = [ch for ch in chapters if ch.scenes]

    return Manuscript(
        root_path=str(target_path),
        files=[str(f) for f in files],
        chapters=chapters,
    )
