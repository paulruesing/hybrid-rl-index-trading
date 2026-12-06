"""
Privacy checks, the single source of truth for the pre-commit hook (.githooks/pre-commit) and scripts/privacy_scan.py.

Blocks: (a) email addresses (allow-list below), (b) notebooks with non-empty outputs, (c) paths under input/ or private/ and
*.env files, (d) Telegram bot tokens and ngrok authtokens. Per-line escape hatch: put ``privacy-ok`` on the line
(e.g. ``# privacy-ok``). A notebook output check cannot be escaped per line: clear the outputs (``nbstripout``).
Stdlib only, so the hook runs without the conda env.
"""
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Iterable, List, Tuple

ESCAPE = "privacy-ok"

# (a) any address, minus the allow-list (reserved example domains, Anthropic's noreply, GitHub's noreply forms).
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}")
EMAIL_ALLOWED_ADDRESSES = {"noreply@anthropic.com"}
EMAIL_ALLOWED_DOMAIN_SUFFIXES = ("example.com", "example.org", "example.net", "users.noreply.github.com")
# The git author's own address is deliberately NOT allowed: that is the address that leaked.

# (c)
BLOCKED_PATH_PREFIXES = ("input/", "private/")
BLOCKED_PATH_SUFFIXES = (".env",)

# (d)
TOKEN_PATTERNS = {
    "Telegram bot token": re.compile(r"(?<![0-9A-Za-z])\d{8,10}:[A-Za-z0-9_-]{35}(?![0-9A-Za-z_-])"),
    "ngrok authtoken": re.compile(r"(?<![0-9A-Za-z])[0-9A-Za-z]{20,30}_[0-9A-Za-z]{20,}(?![0-9A-Za-z_])"),
    "ngrok authtoken (config form)": re.compile(r"authtoken\s*[:=]\s*['\"]?[0-9A-Za-z_]{20,}", re.IGNORECASE),
}

Hit = Tuple[str, int, str, str]      # (path, line number or 0, rule, message)


def email_is_allowed(addr: str) -> bool:
    a = addr.lower()
    return a in EMAIL_ALLOWED_ADDRESSES or any(a.endswith("@" + s) or a.endswith("." + s) for s in EMAIL_ALLOWED_DOMAIN_SUFFIXES)


def check_path(path: str) -> List[Hit]:
    p = path.replace("\\", "/")
    if p.startswith(BLOCKED_PATH_PREFIXES) or p.endswith(BLOCKED_PATH_SUFFIXES):
        return [(path, 0, "path", "files under input/ or private/ and *.env files must never be committed")]
    return []


def check_lines(path: str, lines: Iterable[Tuple[int, str]]) -> List[Hit]:
    """ Email + token checks on (line number, text) pairs. Lines containing ``privacy-ok`` are skipped. """
    hits: List[Hit] = []
    for n, text in lines:
        if ESCAPE in text:
            continue
        for m in EMAIL_RE.finditer(text):
            if not email_is_allowed(m.group(0)):
                hits.append((path, n, "email", f"email address {_mask(m.group(0))}"))
        for name, rx in TOKEN_PATTERNS.items():
            if rx.search(text):
                hits.append((path, n, "token", f"possible {name}"))
    return hits


def check_notebook(path: str, text: str) -> List[Hit]:
    """ A notebook may only be committed with empty outputs (run ``nbstripout``). """
    try:
        nb = json.loads(text)
    except Exception:
        return [(path, 0, "notebook", "notebook is not valid JSON, cannot verify its outputs are empty")]
    n = sum(1 for c in nb.get("cells", []) if c.get("cell_type") == "code" and c.get("outputs"))
    if n:
        return [(path, 0, "notebook", f"{n} code cell(s) have outputs: clear them (nbstripout) before committing")]
    return []


def _mask(s: str) -> str:
    """ Never echo a full finding: the report itself must not re-leak it. """
    return s[:2] + "***" + s[s.rfind("@"):] if "@" in s else s[:3] + "***"


def check_file(path: str, text: str, only_lines: set = None) -> List[Hit]:
    """ All content checks for one file; ``only_lines`` restricts the line checks (staged additions). """
    hits = check_path(path)
    if path.endswith(".ipynb"):
        hits += check_notebook(path, text)
    lines = [(i, t) for i, t in enumerate(text.splitlines(), 1) if only_lines is None or i in only_lines]
    return hits + check_lines(path, lines)


def _git(*args: str, root: Path = None) -> bytes:
    return subprocess.run(["git", *args], cwd=root, capture_output=True, check=True).stdout


def _decode(b: bytes):
    try:
        return b.decode("utf-8")
    except UnicodeDecodeError:
        return None


def scan_tracked(root: Path = None) -> List[Hit]:
    """ The same checks over every tracked file (the current working tree content). """
    root = Path(root or ".").resolve()
    hits: List[Hit] = []
    for rel in _git("ls-files", "-z", root=root).decode().split("\0"):
        if not rel: continue
        hits += check_path(rel)
        f = root / rel
        if not f.is_file(): continue
        text = _decode(f.read_bytes())
        if text is not None:
            hits += [h for h in check_file(rel, text) if h[2] != "path"]
    return hits


def _added_lines(path: str, root: Path) -> set:
    out = _git("diff", "--cached", "-U0", "--no-color", "--", path, root=root).decode("utf-8", "replace")
    added, cur = set(), 0
    for ln in out.splitlines():
        m = re.match(r"@@ -\S+ \+(\d+)(?:,(\d+))? @@", ln)
        if m:
            cur = int(m.group(1)); continue
        if ln.startswith("+") and not ln.startswith("+++"):
            added.add(cur); cur += 1
    return added


def scan_staged(root: Path = None) -> List[Hit]:
    """ Checks on the STAGED content: path rules, notebook outputs (whole blob), email/token only on added lines. """
    root = Path(root or ".").resolve()
    hits: List[Hit] = []
    names = _git("diff", "--cached", "--name-only", "--diff-filter=ACMR", "-z", root=root).decode().split("\0")
    for rel in filter(None, names):
        text = _decode(_git("show", f":{rel}", root=root))
        if text is None:
            hits += check_path(rel); continue
        hits += check_file(rel, text, only_lines=_added_lines(rel, root))
    return hits


def report(hits: List[Hit], stream=sys.stderr) -> None:
    for path, n, rule, msg in hits:
        print(f"  {path}{':' + str(n) if n else ''}  [{rule}] {msg}", file=stream)
