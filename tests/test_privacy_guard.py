"""Privacy guard: checks (scripts/privacy_checks.py), the scan script, and the real pre-commit hook in a throwaway repo.
Fake secrets are assembled from parts so this file never matches its own scan; addresses use example.com."""
import json, os, subprocess, sys, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import privacy_checks as pc

TG = "123456789" + ":" + "AAH" + "x" * 32                       # 9 digits : 35 chars
AT = "@"
BAD = "jane" + AT + "company.org"                                   # not allow-listed, built from parts
BAD2 = "bob" + AT + "company.org"
NGROK = "2" + "a" * 25 + "_" + "B" * 22


def rules(hits): return sorted({h[2] for h in hits})


def test_emails_allow_list_and_masking():
    assert pc.check_lines("a.py", [(1, "x = 'someone@example.com'"), (2, "Co-Authored-By: C <noreply@anthropic.com>"),
                                   (3, "12345+u@users.noreply.github.com")]) == []
    hits = pc.check_lines("a.py", [(7, "contact: jane.doe" + AT + "company.org")])
    assert [(h[1], h[2]) for h in hits] == [(7, "email")] and "jane.doe" not in hits[0][3] and "company" not in hits[0][3] and hits[0][3].endswith("j***@***")
    assert pc.check_lines("a.py", [(1, "jane" + AT + "evilexample.com")])            # suffix match must respect the dot boundary


def test_git_author_address_is_not_allowed_by_default():
    # the address that leaked is the author's own: it must NOT be allowed just because git config knows it
    assert pc.check_lines("a.py", [(1, "me" + AT + "personal-domain.de")]) and not pc.email_is_allowed("me" + AT + "personal-domain.de")


def test_escape_hatch_per_line():
    assert pc.check_lines("a.py", [(1, "x = '" + BAD + "'  # privacy-ok")]) == []
    assert pc.check_lines("a.py", [(1, "x = '" + BAD + "'"), (2, TG + "  # privacy-ok")])[0][1] == 1


def test_token_patterns():
    assert rules(pc.check_lines("c.txt", [(1, f"TOKEN={TG}")])) == ["token"]
    assert rules(pc.check_lines("c.txt", [(1, f"authtoken: {NGROK}")])) == ["token"]
    assert rules(pc.check_lines("c.txt", [(1, "authtoken = 'abcdefghijklmnopqrstuvwxyz0123'")])) == ["token"]  # privacy-ok: fake
    for ok in ("12:34", "python 3.12:latest", "see 2026-12-06 10:11:12", "snake_case_identifier_that_is_long_enough_abc"):
        assert pc.check_lines("c.txt", [(1, ok)]) == [], ok


def test_paths():
    for p in ("input/chatbot.env", "private/key.txt", "src/x/.env", "postgres.env", "input/sub/a.csv", ".env.local", "cfg/.env.prod",
              "src/pkg/input/a.csv", "a/private/b/c.txt", "x.env"):
        assert rules(pc.check_path(p)) == ["path"], p
    for p in ("src/input_utils.py", "docs/inputs.md", "data/private_notes.md", "envfile.txt", "src/input", "env.local.md"):
        assert pc.check_path(p) == [], p


def _nb(outputs): return json.dumps({"cells": [{"cell_type": "code", "source": ["1"], "outputs": outputs},
                                               {"cell_type": "markdown", "source": ["t"]}], "nbformat": 4})


def test_notebooks_need_empty_outputs():
    assert pc.check_notebook("n.ipynb", _nb([])) == []
    h = pc.check_notebook("n.ipynb", _nb([{"output_type": "stream", "text": ["x"]}]))
    assert rules(h) == ["notebook"] and "nbstripout" in h[0][3]
    assert rules(pc.check_notebook("n.ipynb", "{not json")) == ["notebook"]


def _git(d, *a): return subprocess.run(["git", *a], cwd=d, capture_output=True, text=True)


def _repo(tmp):
    _git(tmp, "init", "-q"); _git(tmp, "config", "user.email", "t@example.com"); _git(tmp, "config", "user.name", "t")
    (Path(tmp) / "scripts").mkdir(); (Path(tmp) / ".githooks").mkdir()
    for f in ("scripts/privacy_checks.py", ".githooks/pre-commit", ".githooks/pre-push"):
        (Path(tmp) / f).write_text((ROOT / f).read_text())
    [os.chmod(Path(tmp) / f".githooks/{h}", 0o755) for h in ("pre-commit", "pre-push")]
    _git(tmp, "config", "core.hooksPath", ".githooks")
    _git(tmp, "add", "-A"); r = _git(tmp, "commit", "-q", "-m", "init"); assert r.returncode == 0, r.stderr


def test_real_hook_blocks_and_allows():
    with tempfile.TemporaryDirectory() as tmp:
        _repo(tmp); t = Path(tmp)
        def attempt(name, content):
            f = t / name; f.parent.mkdir(parents=True, exist_ok=True); f.write_text(content)
            _git(tmp, "add", "-f", name); r = _git(tmp, "commit", "-q", "-m", name)
            if r.returncode != 0: _git(tmp, "reset", "-q"); f.unlink()
            return r
        assert attempt("ok.py", "a = 'x@example.com'\n").returncode == 0
        r = attempt("bad.py", "a = '" + BAD + "'\n"); assert r.returncode != 0 and "[email]" in r.stderr and "jane" + AT not in r.stderr
        assert attempt("tok.py", f"t = '{TG}'\n").returncode != 0
        assert attempt("input/x.csv", "a,b\n").returncode != 0
        assert attempt("conf.env", "A=1\n").returncode != 0
        assert attempt("n.ipynb", _nb([{"output_type": "stream", "text": ["x"]}])).returncode != 0
        assert attempt("clean.ipynb", _nb([])).returncode == 0
        assert attempt("esc.py", "a = '" + BAD + "'  # privacy-ok\n").returncode == 0


def test_hook_only_checks_added_lines_so_legacy_lines_do_not_block_unrelated_edits():
    with tempfile.TemporaryDirectory() as tmp:
        _repo(tmp); t = Path(tmp)
        (t / "old.txt").write_text(BAD + "\n"); _git(tmp, "add", "-A"); _git(tmp, "commit", "-q", "--no-verify", "-m", "legacy")
        (t / "old.txt").write_text(BAD + "\nnew harmless line\n"); _git(tmp, "add", "-A")
        assert _git(tmp, "commit", "-q", "-m", "edit").returncode == 0
        (t / "old.txt").write_text(BAD + "\nnew harmless line\n" + BAD2 + "\n"); _git(tmp, "add", "-A")
        assert _git(tmp, "commit", "-q", "-m", "edit2").returncode != 0


def test_scan_script_exit_codes_and_repo_hook_is_versioned_and_executable():
    with tempfile.TemporaryDirectory() as tmp:
        _repo(tmp); t = Path(tmp)
        for f in ("scripts/privacy_scan.py",): (t / f).write_text((ROOT / f).read_text())
        _git(tmp, "add", "-A"); _git(tmp, "commit", "-q", "-m", "scan")
        r = subprocess.run([sys.executable, "scripts/privacy_scan.py"], cwd=tmp, capture_output=True, text=True)
        assert r.returncode == 0 and "0 hit(s)" in r.stdout
        (t / "leak.txt").write_text(BAD + "\n"); _git(tmp, "add", "-A"); _git(tmp, "commit", "-q", "--no-verify", "-m", "leak")
        r = subprocess.run([sys.executable, "scripts/privacy_scan.py"], cwd=tmp, capture_output=True, text=True)
        assert r.returncode == 1 and "leak.txt:1" in r.stdout and "jane" + AT not in r.stdout
    assert os.access(ROOT / ".githooks/pre-commit", os.X_OK)


def test_nbformat3_worksheets_are_covered():
    nb3 = lambda outs: json.dumps({"nbformat": 3, "worksheets": [{"cells": [{"cell_type": "code", "input": "1", "outputs": outs}]}]})
    assert pc.check_notebook("n.ipynb", nb3([])) == []
    assert rules(pc.check_notebook("n.ipynb", nb3([{"output_type": "pyout", "text": ["x"]}]))) == ["notebook"]


def test_non_utf8_files_are_decoded_not_skipped():
    latin1 = ("caf\u00e9 = '" + BAD + "'\n").encode("latin-1")
    assert rules(pc.check_file("a.py", pc._decode(latin1))) == ["email"]
    u16 = ("x = '" + BAD + "'\n").encode("utf-16")                              # with BOM
    assert rules(pc.check_file("a.py", pc._decode(u16))) == ["email"]
    u16le = ("x = '" + BAD + "'\n").encode("utf-16-le")                         # no BOM
    assert rules(pc.check_file("a.py", pc._decode(u16le))) == ["email"]
    assert pc._decode(b"\x89PNG\r\n\x1a\n" + bytes(200)) is None                   # a real binary is skipped, not scanned


def test_added_line_starting_with_plus_plus_is_still_scanned():
    with tempfile.TemporaryDirectory() as tmp:
        _repo(tmp); t = Path(tmp)
        (t / "a.txt").write_text("one\n"); _git(tmp, "add", "-A"); _git(tmp, "commit", "-q", "-m", "a")
        (t / "a.txt").write_text("one\n++ x = '" + BAD + "'\n+++ y\n"); _git(tmp, "add", "-A")
        assert pc._added_lines("a.txt", Path(tmp), "--cached") == {2, 3}
        r = _git(tmp, "commit", "-q", "-m", "b"); assert r.returncode != 0 and "[email]" in r.stderr


def test_type_change_is_scanned():
    with tempfile.TemporaryDirectory() as tmp:
        _repo(tmp); t = Path(tmp)
        (t / "ok.txt").write_text("fine\n"); _git(tmp, "add", "-A"); _git(tmp, "commit", "-q", "-m", "ok")
        (t / "ok.txt").unlink(); os.symlink(BAD, t / "ok.txt"); _git(tmp, "add", "-A")
        assert "T\tok.txt" in _git(tmp, "diff", "--cached", "--name-status").stdout
        assert _git(tmp, "commit", "-q", "-m", "type").returncode != 0


def test_hooks_do_nothing_without_the_script_and_pre_push_scans_commits_and_messages():
    with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as rem:
        _git(rem, "init", "-q", "--bare"); _repo(tmp); t = Path(tmp)
        _git(tmp, "remote", "add", "origin", rem)
        assert _git(tmp, "push", "-q", "origin", "HEAD:refs/heads/main").returncode == 0            # clean push passes
        # a bad commit that skipped pre-commit (cherry-pick / --no-verify) is stopped at push
        (t / "x.py").write_text("a = '" + BAD + "'\n"); _git(tmp, "add", "-A"); _git(tmp, "commit", "-q", "--no-verify", "-m", "x")
        r = _git(tmp, "push", "origin", "HEAD:refs/heads/main")
        assert r.returncode != 0 and "[email]" in r.stderr and "x.py" in r.stderr and "jane" + AT not in r.stderr
        # fix the content but leave the address in the commit MESSAGE
        (t / "x.py").write_text("a = 1\n"); _git(tmp, "add", "-A"); _git(tmp, "commit", "-q", "--amend", "--no-verify", "-m", "contact " + BAD)
        r = _git(tmp, "push", "origin", "HEAD:refs/heads/main")
        assert r.returncode != 0 and "message" in r.stderr
        _git(tmp, "commit", "-q", "--amend", "--no-verify", "-m", "clean message")
        assert _git(tmp, "push", "-q", "origin", "HEAD:refs/heads/main").returncode == 0
        # a NEW branch is checked against commits no remote has, not the whole history
        _git(tmp, "checkout", "-q", "-b", "feat"); (t / "y.py").write_text("b = 2\n"); _git(tmp, "add", "-A"); _git(tmp, "commit", "-q", "-m", "y")
        assert _git(tmp, "push", "-q", "origin", "feat").returncode == 0
        # deleting a branch is not scanned
        assert _git(tmp, "push", "-q", "origin", ":feat").returncode == 0
        # a branch without the script: hooks are a no-op
        (t / "scripts" / "privacy_checks.py").unlink()
        (t / "z.py").write_text("c = '" + BAD + "'\n"); _git(tmp, "add", "-A")
        assert _git(tmp, "commit", "-q", "-m", "z").returncode == 0
        assert _git(tmp, "push", "-q", "origin", "HEAD:refs/heads/other").returncode == 0


def test_absolute_hooks_path_guards_a_worktree_whose_branch_has_no_githooks_even_with_spaces_in_the_path():
    with tempfile.TemporaryDirectory() as base:
        main = Path(base) / "main tree (prod)"; main.mkdir(); _repo(str(main))
        _git(main, "config", "core.hooksPath", str(main / ".githooks"))                      # absolute, contains spaces
        wt = Path(base) / "old history wt"
        assert _git(main, "worktree", "add", "-q", "-b", "old", str(wt)).returncode == 0
        assert _git(wt, "rm", "-q", "-r", ".githooks", "scripts").returncode == 0
        assert _git(wt, "commit", "-q", "--no-verify", "-m", "branch without hooks").returncode == 0   # as an old branch would be
        assert not (wt / ".githooks").exists() and not (wt / "scripts").exists()
        (wt / "bad.py").write_text("a = '" + BAD + "'\n"); _git(wt, "add", "-A")
        r = _git(wt, "commit", "-q", "-m", "bad")
        assert r.returncode != 0 and "[email]" in r.stderr, r.stderr
        _git(wt, "reset", "-q"); (wt / "bad.py").write_text("a = 1\n"); _git(wt, "add", "-A")
        assert _git(wt, "commit", "-q", "-m", "good").returncode == 0


def test_pre_push_new_branch_is_compared_with_the_remote_pushed_to_not_all_remotes():
    with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as ra, tempfile.TemporaryDirectory() as rb:
        for r_ in (ra, rb): _git(r_, "init", "-q", "--bare")
        _repo(tmp); t = Path(tmp)
        _git(tmp, "remote", "add", "a", ra); _git(tmp, "remote", "add", "b", rb)
        (t / "x.py").write_text("a = '" + BAD + "'\n"); _git(tmp, "add", "-A"); _git(tmp, "commit", "-q", "--no-verify", "-m", "x")
        assert _git(tmp, "push", "-q", "--no-verify", "a", "HEAD:refs/heads/main").returncode == 0      # reached remote a unguarded
        r = _git(tmp, "push", "b", "HEAD:refs/heads/main")                                              # new branch on remote b
        assert r.returncode != 0 and "[email]" in r.stderr, r.stderr                                    # must still be scanned
        assert _git(tmp, "push", "-q", "--no-verify", "b", "HEAD:refs/heads/main").returncode == 0
        (t / "y.py").write_text("b = 2\n"); _git(tmp, "add", "-A"); _git(tmp, "commit", "-q", "-m", "y")
        assert _git(tmp, "push", "-q", "b", "HEAD:refs/heads/main").returncode == 0                     # only the new commit is scanned


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"): f(); print("ok", n)
