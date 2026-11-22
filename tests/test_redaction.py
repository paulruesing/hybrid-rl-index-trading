"""
Pins secret redaction (src/utils/redaction.py): the Telegram bot token must never reach stdout/stderr or a
log record, including inside a real `requests` exception URL (the 2026-11-22 leak in workflow.log).
Uses a fake token, no network (the failing host is unresolvable by construction).

Run with `python tests/test_redaction.py`.
"""
import io
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utils import redaction as r

FAKE = "1234567890:AAH-fakeFakeFAKEfake_fakeFAKEfake123"


def test_pattern_redacts_token_in_requests_style_message():
    msg = ("HTTPSConnectionPool(host='api.telegram.org', port=443): Max retries exceeded with url: "
           f"/bot{FAKE}/sendMessage (Caused by NameResolutionError(...))")
    out = r.redact_secrets(msg)
    assert FAKE not in out and FAKE.split(":")[1] not in out
    assert "/bot1234567890:<REDACTED>/sendMessage" in out


def test_registered_secret_redacted_even_if_unusual_shape():
    r.register_secret("s3cr3t-value-xyz")
    assert "s3cr3t-value-xyz" not in r.redact_secrets("token=s3cr3t-value-xyz end")


def test_harmless_text_unchanged():
    s = "Status: 200 at 2026-11-17 16:09, ISIN DE000GW1P177, 86.66 minutes, id 8438405243"
    assert r.redact_secrets(s) == s


def test_stream_wrapper_redacts_print():
    buf = io.StringIO()
    old = sys.stdout
    sys.stdout = r.RedactingStream(buf)
    try:
        print(f"Telegram request failed: url /bot{FAKE}/sendMessage")
    finally:
        sys.stdout = old
    assert FAKE not in buf.getvalue() and "<REDACTED>" in buf.getvalue()


def test_logging_filter_redacts_args_and_msg():
    buf = io.StringIO()
    logger = logging.getLogger("redaction-test")
    h = logging.StreamHandler(buf)
    h.addFilter(r.RedactingFilter())
    logger.addHandler(h); logger.propagate = False
    logger.error("failed: %s", f"/bot{FAKE}/getMe")
    logger.error(f"failed again: {FAKE}")
    assert FAKE not in buf.getvalue() and buf.getvalue().count("<REDACTED>") == 2


def test_real_requests_exception_is_redacted_by_chatbot_path():
    import requests
    try:
        requests.post(f"https://api.telegram.invalid/bot{FAKE}/sendMessage", timeout=2)
        raise AssertionError("expected a RequestException")
    except requests.RequestException as e:
        assert FAKE in str(e) or FAKE.split(":")[1] in str(e)   # the leak is real ...
        assert FAKE not in r.redact_secrets(e)                    # ... and redact_secrets closes it


def test_install_is_idempotent():
    old_out, old_err = sys.stdout, sys.stderr
    try:
        r.install_stream_redaction(); r.install_stream_redaction()
        assert isinstance(sys.stdout, r.RedactingStream) and not isinstance(sys.stdout._stream, r.RedactingStream)
    finally:
        sys.stdout, sys.stderr = old_out, old_err


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn(); print(f"PASS {name}")
        except Exception as e:
            failed += 1; print(f"FAIL {name}: {e!r}")
    print(f"{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
