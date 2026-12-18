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
    craft_notes: str = ""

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
    source_mode: str = "file"
    source_warnings: list[str] = field(default_factory=list)
    compiled_files: list[str] = field(default_factory=list)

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


class SourceAmbiguityError(ValueError):
    """A directory holds more than one copy of the book and no manifest says which is canonical."""


SOURCE_CHOICES = ("auto", "drafts", "manuscript", "compiled")
_SKIP_DIRS = {
    "_to_delete", "parked", "archive", "archived", "backup", "backups",
    "node_modules", "__pycache__", "notes", "characters", "outline", "pitch",
    "data", "panel-excerpts", "panel-out", "panel-send", "fidelity-packets", "fidelity-out",
}


@dataclass
class SourcePlan:
    mode: str
    files: list[Path]
    # Optional chapter grouping from a manifest: [(chapter_title, [scene files])]
    groups: list[tuple[str, list[Path]]] | None = None
    warnings: list[str] = field(default_factory=list)


def _saved_source(target: Path) -> str | None:
    """Source choice persisted by `scan --source` (see ProjectState.save_source)."""
    cfg = target / ".ai-smell" / "source.json"
    try:
        data = json.loads(cfg.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    val = data.get("source") if isinstance(data, dict) else None
    return val if val in SOURCE_CHOICES else None


def _manifest_groups(target: Path) -> list[tuple[str, list[Path]]] | None:
    """Reading order from notes/presented-order-source.json (hand-edited source) or
    notes/presented-order.json (generated record). Returns None if neither is usable."""
    drafts = target / "drafts"
    notes = target / "notes"

    root = target.resolve()
    seen: set[Path] = set()

    def resolve(name: str) -> Path | None:
        name = (name or "").strip()
        if not name:
            return None
        for cand in (target / name, drafts / Path(name).name):
            try:
                real = cand.resolve()
            except OSError:
                continue
            # Never let a manifest pull in (and later patch) a file outside the project.
            if real.is_file() and real.is_relative_to(root):
                if real in seen:
                    return None  # listed twice: parse it once
                seen.add(real)
                return real
        return None

    src = notes / "presented-order-source.json"
    if src.is_file():
        try:
            data = json.loads(src.read_text(encoding="utf-8"))
            groups: list[tuple[str, list[Path]]] = []
            for part in data.get("parts", []):
                for ch in part.get("chapters", []):
                    files = [resolve(sc.get("file", "")) for sc in ch.get("scenes", []) if isinstance(sc, dict)]
                    files = [f for f in files if f]
                    if files:
                        groups.append((ch.get("title") or ch.get("_working_label") or "", files))
            if groups:
                return groups
        except (OSError, json.JSONDecodeError, AttributeError):
            pass

    rec = notes / "presented-order.json"
    if rec.is_file():
        try:
            data = json.loads(rec.read_text(encoding="utf-8"))
            groups = []
            entries = data if isinstance(data, list) else data.get("scenes", data.get("order", []))
            for entry in entries:
                if isinstance(entry, str):
                    f = resolve(entry)
                    if f:
                        groups.append(("", [f]))
                elif isinstance(entry, dict):
                    names = entry.get("files") or [entry.get("file") or entry.get("draft") or entry.get("path") or ""]
                    files = [f for f in (resolve(n) for n in names) if f]
                    if files:
                        groups.append((entry.get("title") or "", files))
            if groups:
                return groups
        except (OSError, json.JSONDecodeError, AttributeError):
            pass
    return None


def _md_files(folder: Path) -> list[Path]:
    files = [p for p in folder.glob("*") if p.is_file() and p.suffix.lower() in {".md", ".txt"}
             and not p.name.startswith((".", "_"))]
    return sorted(files, key=_natural_key)


def _compiled_copies(target: Path) -> list[Path]:
    return sorted(p for p in target.glob("full-manuscript*.md") if p.is_file())


def compiled_reason(path: Path) -> str | None:
    """Why `path` is a generated build artifact (editing it would be lost on rebuild), or None."""
    path = path.resolve()
    project = path.parent
    if path.parent.name == "manuscript":
        project = path.parent.parent
        if (project / "notes" / "presented-order-source.json").is_file():
            return "manuscript/ chapters are built from drafts/ by the project's build step"
        return None
    if path.name.startswith("full-manuscript") and ((project / "drafts").is_dir() or (project / "manuscript").is_dir()):
        return "full-manuscript*.md is compiled from the project's chapter/scene sources"
    return None


def resolve_sources(target: Path, source: str | None = None) -> SourcePlan:
    """Decide which files ARE the book. Never mix copies of the same text.

    auto: a reading-order manifest + drafts/ wins; otherwise a directory holding more than
    one copy (drafts/, manuscript/, full-manuscript*.md) is refused with SourceAmbiguityError
    until the author picks one with --source.
    """
    if target.is_file():
        warnings = []
        reason = compiled_reason(target)
        if reason:
            warnings.append(f"{target.name} is a generated file ({reason}); edits to it are lost on rebuild.")
        return SourcePlan("file", [target], None, warnings)
    if not target.is_dir():
        raise FileNotFoundError(f"Manuscript path not found: {target}")

    # A folder of projects (a story collection, a workspace): each child is its own book with its
    # own drafts/ and compiled copies. Reading them all mixes copies; point at one project.
    nested = sorted(c.name for c in target.iterdir()
                    if c.is_dir() and not c.name.startswith(".") and c.name.lower() not in _SKIP_DIRS
                    and (((c / "drafts").is_dir()
                          and ((c / "notes").is_dir() or (c / "manuscript").is_dir() or _compiled_copies(c)))
                         # a manuscript/-only project with its own compiled copy is a book too
                         or ((c / "manuscript").is_dir() and _compiled_copies(c))))
    saved_or_given = source or _saved_source(target)  # a saved --source manuscript counts too
    own_source = (target / "drafts").is_dir() or (saved_or_given == "manuscript" and (target / "manuscript").is_dir())
    if nested and not own_source:
        raise SourceAmbiguityError(
            f"{target} holds {len(nested)} separate projects ({', '.join(nested[:6])}"
            f"{', ...' if len(nested) > 6 else ''}), each with its own copies. Point the tool at one of them."
        )

    choice = source or _saved_source(target) or "auto"
    if choice not in SOURCE_CHOICES:
        raise ValueError(f"Unknown source '{choice}'. Choose one of: {', '.join(SOURCE_CHOICES)}")
    drafts, manu = target / "drafts", target / "manuscript"
    compiled = _compiled_copies(target)
    groups = _manifest_groups(target) if drafts.is_dir() else None

    if choice == "drafts":
        if groups:
            return SourcePlan("drafts", [f for _, fs in groups for f in fs], groups)
        files = _md_files(drafts) if drafts.is_dir() else []
        if not files:
            raise FileNotFoundError(f"No drafts found under {drafts}")
        return SourcePlan("drafts", files, None, [
            "No reading-order manifest (notes/presented-order-source.json): drafts are read in filename order."
        ])
    if choice == "manuscript":
        files = _md_files(manu) if manu.is_dir() else []
        if not files:
            raise FileNotFoundError(f"No chapter files found under {manu}")
        warns = []
        if drafts.is_dir():
            warns.append("drafts/ also exists and will NOT be updated by edits to manuscript/; sync it separately.")
        return SourcePlan("manuscript", files, None, warns)
    if choice == "compiled":
        if not compiled:
            raise FileNotFoundError(f"No full-manuscript*.md in {target}")
        if len(compiled) > 1:
            raise SourceAmbiguityError(
                f"{len(compiled)} compiled copies in {target} ({', '.join(p.name for p in compiled)}); "
                "point the tool at the one you mean."
            )
        return SourcePlan("compiled", compiled, None, [
            f"{compiled[0].name} is generated; edits to it are lost on rebuild unless synced back."
        ])

    # auto
    if groups:
        return SourcePlan("drafts", [f for _, fs in groups for f in fs], groups)
    copies = [name for name, present in (
        ("drafts/", drafts.is_dir() and bool(_md_files(drafts))),
        ("manuscript/", manu.is_dir() and bool(_md_files(manu))),
        ("full-manuscript*.md", bool(compiled)),
    ) if present]
    if len(compiled) > 1 and not (drafts.is_dir() or manu.is_dir()):
        raise SourceAmbiguityError(
            f"{target} holds {len(compiled)} compiled copies ({', '.join(p.name for p in compiled)}); "
            "point the tool at the one file you mean."
        )
    if len(copies) > 1:
        raise SourceAmbiguityError(
            f"{target} holds {len(copies)} copies of the book ({', '.join(copies)}) and no reading-order "
            "manifest (notes/presented-order-source.json). Re-run scan with "
            "--source drafts|manuscript|compiled to say which one is canonical."
        )
    if copies == ["drafts/"]:
        return SourcePlan("drafts", _md_files(drafts), None)
    if copies == ["manuscript/"]:
        return SourcePlan("manuscript", _md_files(manu), None)

    found: list[Path] = []
    for p in target.rglob("*"):
        if not p.is_file():
            continue
        rel_parts = p.relative_to(target).parts
        if any(part.startswith(".") or part.startswith("_") or part.lower() in _SKIP_DIRS for part in rel_parts[:-1]):
            continue
        if p.name.startswith(".") or p.name.startswith("_"):
            continue
        if p.suffix.lower() not in {".md", ".txt"}:
            continue
        if p.name.endswith(".bak") or "smell-report" in p.name.lower():
            continue
        found.append(p)
    found.sort(key=lambda p: ([s.lower() for s in p.parent.parts], _natural_key(p)))
    if not found:
        raise FileNotFoundError(f"No .md or .txt files found under {target}")
    return SourcePlan("directory", found, None)


def discover_files(target: Path) -> list[Path]:
    """Files that make up the book (see resolve_sources)."""
    return resolve_sources(target).files


_HEADNOTE_RULE_RE = re.compile(r"^---[ \t]*$")
# Emphasized note paragraph: *italic*, **bold**, ***both***, or _underscore_ forms.
_ITALIC_LINE_RE = re.compile(r"^(?:\*{1,3}(?![\s*])|_{1,3}(?![\s_]))")
# A paragraph whose first character is a letter, digit, or opening quote reads as story prose;
# headnote paragraphs open with emphasis or a symbol (*, _, **, ⚠, [, -, etc.).
_PROSE_START_RE = re.compile(r"^(?:[A-Za-z0-9]|[\"“‘'])")
_ENDS_TALLY_RE = re.compile(r"^\*Ends\.[^\n]*\*$")
# Lines that are never author prose: markdown tables, footnote definitions, blockquotes.
# Tables, footnote definitions, blockquotes, and list items (never `* * *` scene breaks).
NON_PROSE_LINE_RE = re.compile(r"^(?:\|.*\|\s*$|\[\^[^\]]+\]:|>|[-+*]\s+(?![-*_\s]*$)\S|\d{1,3}[.)]\s+\S)")


# A line that OPENS with a bold label or an emoji flag, or a short "Label:" line (two words at
# most: "POV:", "Craft note:"). Inline bold or a colon inside a sentence of story is not a marker.
_HEADNOTE_MARK_RE = re.compile(
    r"^\s*(?:[⛔⭐⚠✅❌️\s]*\*\*[^*\n]+\*\*|[⛔⭐⚠✅❌])|^\s*[A-Z][\w'’-]*(?:\s[\w'’-]+)?:\s", re.M)


# "*Don't look back,* I thought" / "Clara whispered": a capitalised speaker then a tag verb.
_STORY_TAG_RE = re.compile(r"(?:I|[A-Z][\w'’-]+)\s+(?:thought|wondered|asked|said|whispered|muttered|told|"
                           r"reminded|murmured|repeated|replied|called|shouted|added|answered)\b")


def _has_headnote_marker(block: str) -> bool:
    """Craft notes carry a marker: a bold label, an emoji flag, a `Label:` line, or an italic
    note of six or more words. Story text (even italic thought) carries none of these.
    Validated against every draft in a 367-scene workspace: only a headless draft lacks one."""
    body = "\n".join(line for line in block.splitlines() if not MD_HEADING_RE.match(line.strip()))
    if _HEADNOTE_MARK_RE.search(body):
        return True
    for para in re.split(r"\n\s*\n", body):
        para = para.strip()
        if para[:1] in {"*", "_"} and not para.startswith("**"):
            inner = para[1:].split(para[0], 1)[0]
            rest = para[len(inner) + 2:].lstrip()
            # A whole-paragraph italic note, or a long italic note; never an italic phrase that
            # opens a line of story ("*Don't look back at the house,* she thought, and turned."):
            # story text continues after the closing mark with a tag or a lowercase clause.
            # (a craft note ends in a period; a thought ends "...house,*" / "?*" / "—*")
            continues_as_story = bool(rest) and (rest[0] in ",;—–" or rest[0].islower()
                                                 or inner.rstrip()[-1:] in {",", "?", "!", "—", "–", "…"}
                                                 or bool(_STORY_TAG_RE.match(rest)))
            if (len(inner.split()) >= 6 and not continues_as_story) or para.rstrip(".").endswith(para[0]):
                return True
    return False


def _story_like_above_rule(text: str) -> bool:
    """A 12+ word paragraph above the rule that starts like story prose and carries no marker."""
    m = re.search(r"(?m)^---[ \t]*$", text)
    if not m:
        return False
    for para in re.split(r"\n\s*\n", text[:m.start()]):
        para = para.strip()
        if (para and not MD_HEADING_RE.match(para) and _PROSE_START_RE.match(para)
                and len(para.split()) >= 12 and not _has_headnote_marker(para)
                and not re.search(r"[*_#`\[]|^\d+[.)]\s", para)):  # notes quote, list and emphasise
            return True
    return False


def split_headnote(text: str, always: bool = False) -> tuple[int, int, str, list[str]] | None:
    """Detect a craft headnote: headings + italic notes above a lone `---` rule.

    Returns (body_char_offset, body_line_index, notes_text, headings) or None. Strict on
    purpose: every paragraph above the rule must be a heading or an italic note, so an
    ordinary chapter that uses `---` as a scene break is never mistaken for one.
    """
    lines = text.splitlines(keepends=True)
    if not lines or lines[0].strip() == "---":
        return None  # YAML frontmatter, handled separately
    offset = 0
    para_first: list[str] = []
    in_para = False
    headings: list[str] = []
    notes: list[str] = []
    for idx, line in enumerate(lines):
        stripped = line.strip()
        if _HEADNOTE_RULE_RE.match(stripped):
            if always and not _has_headnote_marker(text[:offset]):
                # Nothing above the rule looks like a craft note (no bold label, ⛔/⭐ marker,
                # "Label:" line or long italic note): this draft has no headnote and uses `---`
                # as a scene break, or opens with prose/italic thought. Keep it as story text;
                # the caller warns, since a build that strips above the rule would drop it.
                return None
            if always:
                # Project convention (drafts/ built by a manuscript tool): everything above the
                # first lone `---` is the headnote, exactly as the build step strips it.
                return offset + len(line), idx + 1, "\n".join(notes).strip(), headings
            if not notes:
                return None
            if not all(MD_HEADING_RE.match(f) or _ITALIC_LINE_RE.match(f) for f in para_first):
                return None
            return offset + len(line), idx + 1, "\n".join(notes).strip(), headings
        if not stripped:
            in_para = False
        else:
            if not in_para:
                para_first.append(stripped)
                in_para = True
            if MD_HEADING_RE.match(stripped):
                headings.append(stripped.lstrip("#").strip())
                in_para = False
            else:
                notes.append(stripped)
        offset += len(line)
        if idx > 400 and not always:
            return None
    return None


def _extract_blocks(text: str, headnote_always: bool = False) -> list[tuple[str, int, int, int, int, str]]:
    """Split file text into typed blocks with exact char & line offsets.

    Returns list of (kind, char_start, char_end, line_start, line_end, block_text)
    where kind is one of: 'chapter_heading', 'scene_break', 'prose', 'skip'.
    """
    lines = text.splitlines(keepends=True)
    blocks: list[tuple[str, int, int, int, int, str]] = []

    i = 0
    offset = 0
    n = len(lines)

    # Craft headnote above a lone `---`: never prose, never patched. Its headings are kept as
    # structure and its notes as scene metadata ('headnote' block).
    hn = split_headnote(text, always=headnote_always)
    if hn is not None:
        body_offset, body_line, notes_text, headings = hn
        for h in headings[:1]:
            blocks.append(("chapter_heading", 0, 0, 1, 1, h))
        blocks.append(("headnote", 0, body_offset, 1, body_line, notes_text))
        i, offset = body_line, body_offset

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
        if trimmed.strip() and _ENDS_TALLY_RE.match(trimmed.strip()):
            buf_lines.clear()  # drafts' closing word tally (*Ends. 2,571 words.*): build metadata, not prose
            return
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

        if NON_PROSE_LINE_RE.match(stripped):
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


def parse_manuscript(target: str | Path, source: str | None = None) -> Manuscript:
    """Parse a single text/markdown manuscript or a directory of chapter/scene files."""
    target_path = Path(target).expanduser().resolve()
    plan = resolve_sources(target_path, source)

    chapters: list[Chapter] = []
    global_para_idx = 0

    def start_chapter(title: str, file_path: Path) -> Chapter:
        ch_idx = len(chapters) + 1
        ch = Chapter(id=f"ch{ch_idx:02d}", index=ch_idx, title=title, file_path=str(file_path))
        chapters.append(ch)
        return ch

    def start_scene(ch: Chapter, file_path: Path, title: str = "") -> Scene:
        sc_idx = len(ch.scenes) + 1
        sc = Scene(id=f"{ch.id}:s{sc_idx:02d}", chapter_id=ch.id, title=title or f"Scene {sc_idx}",
                   file_path=str(file_path))
        ch.scenes.append(sc)
        return sc

    def add_para(ch: Chapter, sc: Scene, file_path: Path, c_start: int, c_end: int,
                 l_start: int, l_end: int, content: str) -> None:
        nonlocal global_para_idx
        global_para_idx += 1
        p_idx = len(sc.paragraphs) + 1
        sc.paragraphs.append(Paragraph(
            id=f"{sc.id}:p{p_idx:03d}",
            chapter_id=ch.id,
            scene_id=sc.id,
            index_in_scene=p_idx,
            index_global=global_para_idx,
            file_path=str(file_path),
            char_start=c_start,
            char_end=c_end,
            line_start=l_start,
            line_end=l_end,
            text=content,
            word_count=len(content.split()),
            content_hash=_sha256(content),
            is_dialogue_heavy=estimate_dialogue_ratio(content) >= 0.45,
        ))

    def read_blocks(file_path: Path) -> list[tuple[str, int, int, int, int, str]]:
        # The drafts/ headnote convention applies to a draft scanned on its own, too, so a
        # directory scan and a single-file scan see the same prose.
        in_project_drafts = (
            file_path.parent.name == "drafts" and (file_path.parent.parent / "notes").is_dir()
        )
        always = plan.mode == "drafts" or in_project_drafts
        text = file_path.read_text(encoding="utf-8", errors="replace")
        if always and re.search(r"(?m)^---[ \t]*$", text):
            if split_headnote(text, always=True) is None:
                plan.warnings.append(
                    f"{file_path.name}: prose sits above the first '---' rule. It is scanned as story text, "
                    "but a manuscript build that strips everything above that rule (as a headnote) will drop it."
                )
            elif _story_like_above_rule(text):
                plan.warnings.append(
                    f"{file_path.name}: a long plain paragraph above the first '---' was read as headnote "
                    "(as the build reads it). If it is story text, it is missing from the book."
                )
        return _extract_blocks(text, headnote_always=always)

    if plan.groups:
        # Manifest mode: chapters come from the reading order, each file is a scene.
        for ch_title, files in plan.groups:
            chapter: Chapter | None = None
            for file_path in files:
                blocks = read_blocks(file_path)
                heading = next((b[5] for b in blocks if b[0] == "chapter_heading"), "")
                notes = next((b[5] for b in blocks if b[0] == "headnote"), "")
                if chapter is None:
                    chapter = start_chapter(ch_title or heading or file_path.stem, file_path)
                scene = start_scene(chapter, file_path, heading or file_path.stem)
                scene.craft_notes = notes
                for kind, c_start, c_end, l_start, l_end, content in blocks:
                    if kind == "scene_break" and scene.paragraphs:
                        scene = start_scene(chapter, file_path, content)
                        scene.craft_notes = notes
                    elif kind == "prose":
                        add_para(chapter, scene, file_path, c_start, c_end, l_start, l_end, content)
    else:
        for file_path in plan.files:
            blocks = read_blocks(file_path)
            if not blocks:
                continue
            notes = next((b[5] for b in blocks if b[0] == "headnote"), "")
            has_chapter_headings = any(b[0] == "chapter_heading" for b in blocks)
            current_chapter: Chapter | None = None
            current_scene: Scene | None = None
            if not has_chapter_headings or blocks[0][0] != "chapter_heading":
                default_title = file_path.stem.replace("_", " ").replace("-", " ").strip()
                current_chapter = start_chapter(default_title, file_path)
                current_scene = start_scene(current_chapter, file_path)
                current_scene.craft_notes = notes
            for kind, c_start, c_end, l_start, l_end, content in blocks:
                if kind == "headnote":
                    continue
                if kind == "chapter_heading":
                    if current_chapter and not current_chapter.paragraphs and current_chapter.file_path == str(file_path):
                        current_chapter.title = content
                        if not current_chapter.scenes:
                            current_scene = start_scene(current_chapter, file_path)
                    else:
                        current_chapter = start_chapter(content, file_path)
                        current_scene = start_scene(current_chapter, file_path)
                    if current_scene is not None and not current_scene.craft_notes:
                        current_scene.craft_notes = notes
                elif kind == "scene_break":
                    if current_chapter is None:
                        current_chapter = start_chapter(file_path.stem, file_path)
                    if current_scene and current_scene.paragraphs:
                        current_scene = start_scene(current_chapter, file_path, title=content)
                    elif current_scene and content:
                        current_scene.title = content
                elif kind == "prose":
                    if current_chapter is None:
                        current_chapter = start_chapter(file_path.stem, file_path)
                    if current_scene is None:
                        current_scene = start_scene(current_chapter, file_path)
                    add_para(current_chapter, current_scene, file_path, c_start, c_end, l_start, l_end, content)

    for ch in chapters:
        ch.scenes = [s for s in ch.scenes if s.paragraphs]
    chapters = [ch for ch in chapters if ch.scenes]

    return Manuscript(
        root_path=str(target_path),
        files=[str(f) for f in plan.files],
        chapters=chapters,
        source_mode=plan.mode,
        source_warnings=list(plan.warnings),
        compiled_files=[str(f) for f in plan.files if compiled_reason(f)],
    )
