"""
Privacy checks, the single source of truth for the pre-commit hook (.githooks/pre-commit) and scripts/privacy_scan.py.

Blocks: (a) email addresses (allow-list below), (b) notebooks with non-empty outputs, (c) paths under input/ or private/ and
*.env / .env.* files (at any depth), (d) Telegram bot tokens and ngrok authtokens. Also commit messages (pre-push). Per-line escape hatch: put ``privacy-ok`` on the line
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

# (c) input/ or private/ as a directory at ANY depth, *.env, .env, .env.*
BLOCKED_DIR_NAMES = ("input", "private")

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
    parts = path.replace("\\", "/").split("/")
    base = parts[-1]
    bad = (any(d in BLOCKED_DIR_NAMES for d in parts[:-1]) or base.endswith(".env") or base == ".env" or base.startswith(".env."))
    if bad:
        return [(path, 0, "path", "files under input/ or private/ (any depth) and *.env / .env.* files must never be committed")]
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


def _nb_cells(nb: dict) -> list:
    """ nbformat 4: cells; nbformat 3: worksheets -> cells. """
    cells = list(nb.get("cells", []))
    for ws in nb.get("worksheets", []) or []:
        cells += ws.get("cells", [])
    return cells


def check_notebook(path: str, text: str) -> List[Hit]:
    """ A notebook may only be committed with empty outputs (run ``nbstripout``). Handles nbformat 3 and 4. """
    try:
        nb = json.loads(text)
        n = sum(1 for c in _nb_cells(nb) if c.get("cell_type") == "code" and c.get("outputs"))
    except Exception:
        return [(path, 0, "notebook", "notebook is not valid JSON, cannot verify its outputs are empty")]
    if n:
        return [(path, 0, "notebook", f"{n} code cell(s) have outputs: clear them (nbstripout) before committing")]
    return []


def _mask(s: str) -> str:
    """ Never echo a finding: at most 1 character survives; an address loses its domain as well. """
    return s[:1] + "***@***" if "@" in s else s[:1] + "***"


def check_file(path: str, text: str, only_lines: set = None) -> List[Hit]:
    """ All content checks for one file; ``only_lines`` restricts the line checks (staged additions). """
    hits = check_path(path)
    if path.endswith(".ipynb"):
        hits += check_notebook(path, text)
    lines = [(i, t) for i, t in enumerate(text.splitlines(), 1) if only_lines is None or i in only_lines]
    return hits + check_lines(path, lines)


EMPTY_TREE = "4b825dc642cb6eb9a060e54bf8d69288fbee4904"
ZERO = "0" * 40


def _git(*args: str, root: Path = None) -> bytes:
    return subprocess.run(["git", *args], cwd=root, capture_output=True, check=True).stdout


def _decode(b: bytes):
    """ Text of a blob with errors replaced (never skipped); UTF-16 recognised by BOM or NUL pattern; other binary -> None. """
    if b[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return b.decode("utf-16", errors="replace")
    head = b[:4000]
    if b"\x00" in head:
        even, odd = head[0::2].count(0), head[1::2].count(0)
        half = max(len(head) // 2, 1)
        if odd > 0.3 * half and even < 0.05 * half: return b.decode("utf-16-le", errors="replace")
        if even > 0.3 * half and odd < 0.05 * half: return b.decode("utf-16-be", errors="replace")
        return None                      # genuinely binary (images, pickles, checkpoints)
    return b.decode("utf-8", errors="replace")


def scan_tracked(root: Path = None) -> List[Hit]:
    """ The same checks over every tracked file (the current working tree content). """
    root = Path(root or ".").resolve()
    hits: List[Hit] = []
    for rel in _git("ls-files", "-z", root=root).decode("utf-8", "replace").split("\0"):
        if not rel: continue
        hits += check_path(rel)
        f = root / rel
        if not f.is_file(): continue
        text = _decode(f.read_bytes())
        if text is not None:
            hits += [h for h in check_file(rel, text) if h[2] != "path"]
    return hits


def _added_lines(path: str, root: Path, *diff_args: str) -> set:
    """ New-file line numbers added by ``git diff <diff_args> -- path``. '+++' is a header only before the first hunk. """
    out = _git("diff", "--no-ext-diff", "--no-textconv", "--no-color", "-U0", *diff_args, "--", path, root=root).decode("utf-8", "replace")
    added, cur, in_hunk = set(), 0, False
    for ln in out.splitlines():
        m = re.match(r"@@ -\S+ \+(\d+)(?:,(\d+))? @@", ln)
        if m:
            cur, in_hunk = int(m.group(1)), True; continue
        if in_hunk and ln.startswith("+"):
            added.add(cur); cur += 1
    return added


def scan_staged(root: Path = None) -> List[Hit]:
    """ Checks on the STAGED content: path rules, notebook outputs (whole blob), email/token only on added lines. """
    root = Path(root or ".").resolve()
    hits: List[Hit] = []
    names = _git("diff", "--cached", "--name-only", "--diff-filter=ACMRT", "-z", root=root).decode("utf-8", "replace").split("\0")
    for rel in filter(None, names):
        text = _decode(_git("show", f":{rel}", root=root))
        if text is None:
            hits += check_path(rel); continue
        hits += check_file(rel, text, only_lines=_added_lines(rel, root, "--cached"))
    return hits


def scan_commit(sha: str, root: Path = None) -> List[Hit]:
    """ One commit: its message, and the files it changes (vs its first parent; the empty tree for a root commit). """
    root = Path(root or ".").resolve()
    tag = sha[:8]
    msg = _git("log", "-1", "--format=%B", sha, root=root).decode("utf-8", "replace")
    hits = check_lines(f"commit {tag} message", list(enumerate(msg.splitlines(), 1)))
    parents = _git("rev-list", "--parents", "-n", "1", sha, root=root).decode().split()[1:]
    base = parents[0] if parents else EMPTY_TREE
    names = _git("diff", "--no-ext-diff", "--no-textconv", "--name-only", "--diff-filter=ACMRT", "-z", base, sha,
                 root=root).decode("utf-8", "replace").split("\0")
    for rel in filter(None, names):
        label = f"{tag}:{rel}"
        hits += [(label,) + h[1:] for h in check_path(rel)]
        text = _decode(_git("show", f"{sha}:{rel}", root=root))
        if text is not None:
            hits += [(label,) + h[1:] for h in check_file(rel, text, only_lines=_added_lines(rel, root, base, sha)) if h[2] != "path"]
    return hits


def scan_push(stdin_lines: Iterable[str], root: Path = None, remote: str = None) -> List[Hit]:
    """
    pre-push: ``<local ref> <local sha> <remote ref> <remote sha>`` per line. Scans every commit being pushed
    (remote..local; for a new remote branch the commits the REMOTE BEING PUSHED TO has no ref for, ``--remotes=<name>``, so a commit that
    only reached another remote is still scanned), message and content. Cherry-pick and merge skip
    pre-commit, so this is the guard that covers them.
    """
    root = Path(root or ".").resolve()
    hits: List[Hit] = []
    seen = set()
    for line in stdin_lines:
        parts = line.split()
        if len(parts) < 4 or parts[1] == ZERO: continue                 # branch deletion
        local, remote_sha = parts[1], parts[3]
        rng = [local, "--not", f"--remotes={remote}" if remote else "--remotes"] if remote_sha == ZERO else [f"{remote_sha}..{local}"]
        for sha in _git("rev-list", *rng, root=root).decode().split():
            if sha not in seen:
                seen.add(sha); hits += scan_commit(sha, root)
    return hits


def report(hits: List[Hit], stream=sys.stderr) -> None:
    for path, n, rule, msg in hits:
        print(f"  {path}{':' + str(n) if n else ''}  [{rule}] {msg}", file=stream)


def main(argv: List[str]) -> int:
    root = Path(subprocess.run(["git", "rev-parse", "--show-toplevel"], capture_output=True, text=True).stdout.strip() or ".")
    mode = argv[1] if len(argv) > 1 else "--staged"
    hits = scan_push(sys.stdin, root, argv[2] if len(argv) > 2 else None) if mode == "--pre-push" else scan_staged(root)
    if hits:
        print(f"{'pre-push' if mode == '--pre-push' else 'pre-commit'}: privacy guard blocked this:", file=sys.stderr)
        report(hits)
        print("Fix it (clear notebook outputs with nbstripout, unstage/remove input/ private/ *.env, remove the address/token, "
              "reword the commit message), or mark a deliberate line with '# privacy-ok'. --no-verify defeats the guard.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
