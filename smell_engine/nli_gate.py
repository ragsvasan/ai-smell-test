"""Layer B of the fidelity gate: a local, offline NLI cross-encoder (v4 Phase 3).

The deterministic gate (fidelity.py) enforces what word lists can prove: names, numbers, quotes,
speakers, POV, tense, operators. It cannot prove that "amused" -> "resented" or "bought from" ->
"sold to" changed who did what. An NLI model can. This layer is ADDITIVE: it can only add hard
failures to an LLM edit; it never waives a deterministic block, and it never judges the author's
own text.

Model: DeBERTa-v3-base trained on MNLI/FEVER/ANLI, INT8 ONNX build (~245 MB), run with
onnxruntime on CPU. Installed once with `novel_smell.py install-nli`; nothing is fetched at
verification time. When it is not installed the layer reports itself as not run, and a project
that sets `"require_nli": true` in its config fails closed.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Protocol

MODEL_REPO = "Xenova/DeBERTa-v3-base-mnli-fever-anli"
MODEL_REVISION = "72a1ce83a0144efaf828b3c3844320a61197a53d"  # pinned: a moved tag cannot swap the model
MODEL_FILES = ("config.json", "tokenizer.json", "onnx/model_quantized.onnx")
# Pinned in code, from the hub's metadata for MODEL_REVISION: (size, kind, digest). LFS files by
# SHA-256, small git files by git blob SHA-1. The on-disk manifest is a record, never a source of trust.
PINNED = {
    "config.json": (1048, "git", "b0f229570684bf8ac70d45691d037ff267573517"),
    "tokenizer.json": (8656551, "git", "9bbea7ec181466567dc3d7dfd8bc69fd537c3f7c"),
    "onnx/model_quantized.onnx": (244291931, "sha256",
                                  "ab9da76bb06054ea6b921560c1ecf5683a9e4d96f0ea73d78d3b4a8990aea882"),
}
MANIFEST = "ai-smell-manifest.json"
MAX_TOKENS = 256

# Thresholds: starting points from the spec; calibrate with `evals/run_redteam.py --nli` on every suite.
CONTRA_BLOCK = 0.40          # NLI-1: either direction contradicts
PIVOT_ENTAIL_EXEMPT = 0.85   # NLI-1 exemption: "not X but Y" -> "Y" collapses entail forward
NEW_CLAUSE_ENTAIL = 0.55     # NLI-2: a clause the rewrite added must follow from the scene
EQUIV_ENTAIL = 0.60          # NLI-3: an unflagged sentence's original must still entail the edit
FIGURATIVE_CONTRA = 0.35     # NLI-3: a flagged figurative span may change, but not contradict
TRIM_CONTRA = 0.25           # NLI-4: a trim may not contradict what it trimmed
TRIM_ENTAIL = 0.55           # NLI-4: ... and must follow from it, unless it cut a flagged span


def model_dir() -> Path:
    base = os.environ.get("AI_SMELL_NLI_DIR")
    return Path(base).expanduser() if base else Path.home() / ".cache" / "ai-smell-test" / "nli-deberta-v3-base-int8"


class NLIUnscorable(RuntimeError):
    """A pair the model cannot score whole (the sentence under test alone is too long)."""


class NLIModel(Protocol):
    def predict(self, pairs: list[tuple[str, str]]) -> list[dict[str, float]]: ...


@dataclass
class _OnnxNLI:
    session: Any
    tokenizer: Any
    labels: dict[int, str]
    input_names: set[str]

    def predict(self, pairs: list[tuple[str, str]]) -> list[dict[str, float]]:
        import numpy as np

        out: list[dict[str, float]] = []
        for premise, hypothesis in pairs:
            # truncation (set at load) drops the premise's OLDEST tokens; the hypothesis is never cut
            try:
                enc = self.tokenizer.encode(premise, hypothesis)
            except Exception as exc:  # noqa: BLE001 — the hypothesis alone does not fit
                raise NLIUnscorable(str(exc)) from exc
            ids = enc.ids
            if len(ids) > MAX_TOKENS:
                raise NLIUnscorable(f"pair is {len(ids)} tokens")
            feed = {"input_ids": np.array([ids], dtype=np.int64),
                    "attention_mask": np.array([[1] * len(ids)], dtype=np.int64)}
            if "token_type_ids" in self.input_names:
                feed["token_type_ids"] = np.array([enc.type_ids], dtype=np.int64)
            logits = self.session.run(None, {k: v for k, v in feed.items() if k in self.input_names})[0][0]
            ex = np.exp(logits - logits.max())
            probs = ex / ex.sum()
            out.append({self.labels[i]: float(p) for i, p in enumerate(probs)})
        return out


_MODEL: dict[str, Any] = {}
_TEST_MODEL: list[NLIModel | None] = [None]


def set_test_model(model: NLIModel | None) -> None:
    """Install a stand-in model (tests only)."""
    _TEST_MODEL[0] = model


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_blob_sha1(path: Path) -> str:
    h = hashlib.sha1()  # noqa: S324 — git's own content address, compared to a pinned value
    h.update(f"blob {path.stat().st_size}\0".encode())
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _file_ok(path: Path, name: str, full: bool) -> bool:
    size, kind, digest = PINNED[name]
    if not path.is_file() or path.stat().st_size != size:
        return False
    if not full:
        return True
    return (_sha256(path) if kind == "sha256" else _git_blob_sha1(path)) == digest


def _verify_manifest(d: Path, full: bool = False) -> bool:
    """Every model file matches the digests pinned in code (sizes only unless `full`)."""
    return all(_file_ok(d / name, name, full) for name in MODEL_FILES)


def _verified_bytes(d: Path) -> dict[str, bytes] | None:
    """Read each model file once and check THOSE bytes against the pinned digests, so what is
    loaded is exactly what was verified (no swap between check and load)."""
    out = {}
    for name in MODEL_FILES:
        size, kind, digest = PINNED[name]
        try:
            data = (d / name).read_bytes()
        except OSError:
            return None
        got = (hashlib.sha256(data).hexdigest() if kind == "sha256"
               else hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest())  # noqa: S324
        if len(data) != size or got != digest:
            return None
        out[name] = data
    return out


def get_model() -> NLIModel | None:
    """The installed model, or None. Loaded once, from bytes checked against the pinned digests."""
    if _TEST_MODEL[0] is not None:
        return _TEST_MODEL[0]
    if "model" in _MODEL:
        return _MODEL["model"]
    d = model_dir()
    sig = _dir_signature(d)
    if _MODEL.get("failed") == sig:
        return None  # this exact install already failed verification in this process
    model = _load(d)
    if model is None:
        _MODEL["failed"] = sig
    else:
        _MODEL["model"] = model
    return model


def _dir_signature(d: Path) -> tuple:
    out = [str(d)]
    for name in MODEL_FILES:
        try:
            st = (d / name).stat()
            out.append((name, st.st_size, st.st_mtime_ns))
        except OSError:
            out.append((name, None))
    return tuple(out)


def _load(d: Path) -> NLIModel | None:
    if not _verify_manifest(d):  # cheap size check before reading 245 MB
        return None
    try:
        import onnxruntime as ort
        from tokenizers import Tokenizer
    except ImportError:
        return None
    blobs = _verified_bytes(d)
    if blobs is None:
        return None
    try:
        cfg = json.loads(blobs["config.json"].decode("utf-8"))
        labels = {int(k): str(v).lower() for k, v in cfg["id2label"].items()}
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        session = ort.InferenceSession(blobs["onnx/model_quantized.onnx"], opts, providers=["CPUExecutionProvider"])
        tok = Tokenizer.from_str(blobs["tokenizer.json"].decode("utf-8"))
        tok.enable_truncation(MAX_TOKENS, strategy="only_first", direction="left")
    except Exception:  # noqa: BLE001 — a broken install is "not available", reported by nli_status
        return None
    return _OnnxNLI(session, tok, labels, {i.name for i in session.get_inputs()})


def nli_status() -> dict[str, Any]:
    d = model_dir()
    return {"installed": _verify_manifest(d), "dir": str(d), "repo": MODEL_REPO, "revision": MODEL_REVISION,
            "loaded": get_model() is not None}


def install(progress: Callable[[str], None] = print) -> dict[str, Any]:
    """Download the pinned files into a fresh temp dir, verify them against the digests pinned in
    code, then move them into model_dir(). Nothing unverified ever lands where the loader looks."""
    import shutil
    import tempfile

    from huggingface_hub import hf_hub_download

    d = model_dir()
    d.mkdir(parents=True, exist_ok=True)
    (d / MANIFEST).unlink(missing_ok=True)
    _MODEL.clear()
    with tempfile.TemporaryDirectory(dir=d.parent) as tmp:
        for name in MODEL_FILES:
            progress(f"fetching {MODEL_REPO}@{MODEL_REVISION[:8]} {name} ...")
            path = Path(hf_hub_download(MODEL_REPO, name, revision=MODEL_REVISION, local_dir=tmp))
            if not _file_ok(path, name, full=True):
                raise RuntimeError(f"{name}: size or digest does not match the pinned value; not installed")
        for name in MODEL_FILES:
            dest = d / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            os.replace(Path(tmp) / name, dest)
        shutil.rmtree(Path(tmp) / ".cache", ignore_errors=True)
    (d / MANIFEST).write_text(json.dumps({"repo": MODEL_REPO, "revision": MODEL_REVISION,
                                          "pinned": {k: list(v) for k, v in PINNED.items()},
                                          "installed_at": __import__("time").time()}, indent=2), encoding="utf-8")
    return nli_status()


# ---------------------------------------------------------------------------
# Decision rules
# ---------------------------------------------------------------------------

_WORD_RE = re.compile(r"[^\W_]+(?:['’-][^\W_]+)*")


def _lemmas(text: str) -> set[str]:
    from .fidelity import _FUNCTION_WORDS

    return {w.lower() for w in _WORD_RE.findall(text)} - _FUNCTION_WORDS


def _new_clauses(orig: str, new: str) -> list[str]:
    """Relative/appositive/adverbial clauses in `new` that share < 50% content words with `orig`,
    rewritten as declaratives ("Arthur, who had lost his ship," -> "Arthur had lost his ship")."""
    from .fidelity import _nlp

    nlp = _nlp()
    if nlp is None:
        return []
    have = _lemmas(orig)
    out = []
    for t in nlp(new):
        if t.dep_ not in {"relcl", "appos", "acl", "advcl"}:
            continue
        clause = " ".join(x.text for x in t.subtree)
        words = _lemmas(clause)
        if not words or len(words & have) / len(words) >= 0.5:
            continue
        head = t.head
        head_np = " ".join(x.text for x in head.subtree if x.i <= head.i and x.i >= head.left_edge.i
                           and x.dep_ not in {"relcl", "appos", "punct"} and x.i not in {y.i for y in t.subtree})
        if t.dep_ == "relcl":
            body = re.sub(r"^(?:who|which|that)\s+", "", clause, flags=re.IGNORECASE)
            m = re.match(r"(?i)whose\s+(.*)", body)
            clause = f"{head_np}'s {m.group(1)}" if m else f"{head_np} {body}"
        elif t.dep_ == "appos":
            clause = f"{head_np} is {clause}"
        out.append(re.sub(r"\s+([,.;:!?’'])", r"\1", clause).strip(" ,"))
    return out


def _overlap(a: str, b: str) -> float:
    ta, tb = _lemmas(a), _lemmas(b)
    return len(ta & tb) / len(ta) if ta else 0.0


def check_nli(
    original_para: str,
    proposed_para: str,
    action: str,
    changed: list[int],
    flagged_spans: list[str],
    scene_window: str,
    trimmed_spans: list[str] | None = None,
) -> dict[str, Any]:
    """Apply rules NLI-1..NLI-4 to each changed sentence run. Returns {"ran", "hard", "warnings", "scores"}.

    `flagged_spans`: verified tells (static findings that are not closers or whole-paragraph matches,
    and verified scene-audit quotes): rewriting or cutting those is the sanctioned fix."""
    import difflib

    from .fidelity import sentence_spans

    model = get_model()
    res: dict[str, Any] = {"ran": model is not None, "hard": [], "warnings": [], "scores": []}
    if model is None or action in {"keep_voice", "cut_span"} or not proposed_para.strip():
        return res
    so = [s for _, _, s in sentence_spans(original_para)]
    sn = [s for _, _, s in sentence_spans(proposed_para)]
    # align sentences so a rewrite that splits or merges sentences is still judged run by run
    runs: list[tuple[int, str, str]] = []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, so, sn, autojunk=False).get_opcodes():
        if tag == "equal" or i2 == i1 or j2 == j1:
            continue  # pure insertions are judged as new clauses/facts elsewhere; pure cuts are cuts
        runs.append((i1, " ".join(so[i1:i2]), " ".join(sn[j1:j2])))
    flagged = [f.lower() for f in flagged_spans if f and f.strip()]
    for i, a_sent, b_sent in runs:
        ctx = so[i - 1] if i > 0 and so[i - 1] in sn else ""
        a = f"{ctx} {a_sent}".strip()
        b = f"{ctx} {b_sent}".strip()
        try:
            fwd, rev = model.predict([(a, b), (b, a)])
        except NLIUnscorable:
            res["hard"].append(f"NLI: sentence {i} is too long to verify; split the edit.")
            continue
        res["scores"].append({"sentence": i, "fwd": fwd, "rev": rev})
        con = max(fwd.get("contradiction", 0.0), rev.get("contradiction", 0.0))
        label = f"sentence {i}"
        was_flagged = any(f in a_sent.lower() for f in flagged)
        if action == "trim_clause":
            cut_flagged = any(max((_overlap(t, f) for f in flagged), default=0.0) >= 0.5 for t in trimmed_spans or [])
            if fwd.get("contradiction", 0.0) >= TRIM_CONTRA:
                res["hard"].append(f"NLI: the trim of {label} contradicts the original (p={fwd['contradiction']:.2f}).")
            elif fwd.get("entailment", 0.0) < TRIM_ENTAIL and not cut_flagged:
                res["hard"].append(f"NLI: the trimmed {label} no longer follows from the original "
                                   f"(p_entail={fwd.get('entailment', 0.0):.2f}); the cut clause carried meaning.")
            continue
        pivot_collapse = was_flagged and fwd.get("entailment", 0.0) > PIVOT_ENTAIL_EXEMPT
        if con >= CONTRA_BLOCK and not pivot_collapse:
            res["hard"].append(f"NLI: {label} now contradicts the original (p_contra={con:.2f}).")
            continue
        # Tightening drops words, so the shorter text rarely entails the longer one back; what an
        # unflagged sentence must keep is that the original still entails the edit (nothing added
        # or changed). Facts it drops are the deterministic gate's job (names, numbers, quotes).
        if not was_flagged and fwd.get("entailment", 0.0) < EQUIV_ENTAIL:
            res["hard"].append(f"NLI: {label} carried no flagged tell but its meaning changed "
                               f"(entail fwd={fwd.get('entailment', 0.0):.2f}, rev={rev.get('entailment', 0.0):.2f}).")
            continue
        # "Not X, but Y" -> "Y" reads as a contradiction backwards; judge a collapse forwards only
        fig = fwd.get("contradiction", 0.0) if pivot_collapse else con
        if was_flagged and fig >= FIGURATIVE_CONTRA:
            res["hard"].append(f"NLI: the rewrite of flagged {label} contradicts it (p_contra={fig:.2f}).")
            continue
        for clause in _new_clauses(a_sent, b_sent):
            try:
                (ent,) = model.predict([(f"{scene_window} {a_sent}".strip(), clause)])
            except NLIUnscorable:
                res["hard"].append(f"NLI: could not verify the added clause ('{clause}').")
                continue
            if ent.get("entailment", 0.0) < NEW_CLAUSE_ENTAIL:
                res["hard"].append(f"NLI: the rewrite adds a clause the scene does not support ('{clause}', "
                                   f"p_entail={ent.get('entailment', 0.0):.2f}).")
    return res
