"""Deterministic feature extraction for the difficulty classifier.

This is the single source of truth for features. The training script and the
runtime orchestrator must both import this module, so the features the model
is trained on are identical to the features it sees in production.

Two feature groups:
  1. Cheap string/regex features (no dependencies, always available).
  2. A sentence embedding (bge-small) that captures prompt *meaning*. The
     plain string features only measured length, so the model could only learn
     "longer = harder". The embedding gives the model what the task is about.

The embedding model is loaded lazily and cached. If sentence-transformers is
not installed, embedding falls back to a zero vector so the pipeline still
runs (with cheap features only) -- but train and runtime must match, so either
both have it or neither does.
"""
import re

# ---- Embedding config -------------------------------------------------------
EMBED_MODEL_NAME = "BAAI/bge-small-en-v1.5"
EMBED_DIM = 384  # bge-small-en-v1.5 output size
EMBED_COLS = [f"emb_{i}" for i in range(EMBED_DIM)]

# ---- Cheap feature config ---------------------------------------------------
CHEAP_FEATURE_NAMES = [
    "char_len",
    "word_len",
    "line_count",
    "has_stack_trace",
    "has_code_block",
    "num_code_fences",
    "mentions_files",
    "question_marks",
    "kw_typo",
    "kw_refactor",
    "kw_security",
    "kw_concurrency",
    "kw_test",
    "coding_task",
    "math_task",
    "requires_reasoning",
]

# Full ordered feature list = cheap features followed by embedding dims.
FEATURE_NAMES = CHEAP_FEATURE_NAMES + EMBED_COLS

_RE_STACK_TRACE = re.compile(r"Traceback|at .+\(.+:\d+\)|Exception|\berror\b", re.I)
_RE_FILES = re.compile(r"\b[\w/]+\.\w{1,5}\b")
_RE_TYPO = re.compile(r"\btypo|rename|comment|docstring|lint\b", re.I)
_RE_REFACTOR = re.compile(r"\brefactor|redesign|architecture|migrate|restructure\b", re.I)
_RE_SECURITY = re.compile(r"\bsecurity|auth|encrypt|vulnerab|injection\b", re.I)
_RE_CONCURRENCY = re.compile(r"\bconcurren|async|thread|race condition|mutex|lock\b", re.I)
_RE_TEST = re.compile(r"\bunit test|pytest|test case|integration test\b", re.I)

# Lazy singleton for the embedding model.
_embed_model = None


def _get_embed_model():
    global _embed_model
    if _embed_model is None:
        from sentence_transformers import SentenceTransformer

        _embed_model = SentenceTransformer(EMBED_MODEL_NAME)
    return _embed_model


def cheap_features(
    prompt: str,
    *,
    coding_task: bool = False,
    math_task: bool = False,
    requires_reasoning: bool = False,
) -> dict:
    """Return the cheap (non-embedding) features for one prompt."""
    prompt = prompt or ""
    lines = prompt.splitlines()
    return {
        "char_len": len(prompt),
        "word_len": len(prompt.split()),
        "line_count": len(lines),
        "has_stack_trace": int(bool(_RE_STACK_TRACE.search(prompt))),
        "has_code_block": int("```" in prompt),
        "num_code_fences": prompt.count("```"),
        "mentions_files": len(_RE_FILES.findall(prompt)),
        "question_marks": prompt.count("?"),
        "kw_typo": int(bool(_RE_TYPO.search(prompt))),
        "kw_refactor": int(bool(_RE_REFACTOR.search(prompt))),
        "kw_security": int(bool(_RE_SECURITY.search(prompt))),
        "kw_concurrency": int(bool(_RE_CONCURRENCY.search(prompt))),
        "kw_test": int(bool(_RE_TEST.search(prompt))),
        "coding_task": int(bool(coding_task)),
        "math_task": int(bool(math_task)),
        "requires_reasoning": int(bool(requires_reasoning)),
    }


def embed_prompts(prompts: list[str]):
    """Return an (n, EMBED_DIM) numpy array of embeddings for a batch.

    Batched because encoding one-at-a-time is far slower at training time.
    """
    import numpy as np

    try:
        model = _get_embed_model()
    except ImportError:
        # sentence-transformers not installed: fall back to zeros so the
        # pipeline still runs on cheap features only.
        return np.zeros((len(prompts), EMBED_DIM), dtype="float32")

    return model.encode(  #importált kicsi modellel cpu-n embeddingek számítása (BAAI/bge-small-en-v1.5)
        prompts,
        batch_size=64,
        show_progress_bar=False,
        normalize_embeddings=True,
    )


def embed_prompt(prompt: str):
    """Return a single (EMBED_DIM,) embedding. Used at runtime, one prompt."""
    return embed_prompts([prompt or ""])[0]
