"""
Secret redaction for everything that reaches the launchd logs (FINDINGS_LEDGER.md #75 follow-up, 2026-11-22).

`requests` exceptions embed the full request URL, and the Telegram Bot API puts the bot token IN the URL
(`/bot<token>/sendMessage`). `TelegramChatbot._post` printed such exceptions verbatim, so
`~/Library/Logs/hybrid_rl_trading/workflow.log` holds the token in plaintext 12 times (NameResolutionError
retries). Three layers, so a new print or log call can't reintroduce the leak:
  - `redact_secrets(text)`: pattern-based (any Telegram-shaped token) plus explicitly registered secrets.
  - `RedactingFilter`: a logging.Filter that rewrites record messages/args.
  - `install_stream_redaction()`: wraps sys.stdout/sys.stderr, since launchd redirects both straight
    into the log files and most of this codebase uses print().
"""
import logging
import re
import sys

# Telegram bot token: <bot id, 8-10 digits>:<35-char secret>. Matches with or without the "bot" URL prefix.
_TELEGRAM_TOKEN = re.compile(r"(?<!\d)(\d{8,10}):[A-Za-z0-9_-]{30,}")
REDACTED = "<REDACTED>"
_registered = set()


def register_secret(secret: str) -> None:
    """ Redact this exact string everywhere from now on (e.g. a token loaded from chatbot.env). """
    if secret and len(secret) >= 8:
        _registered.add(secret)


def redact_secrets(text) -> str:
    """ Return `text` (str() of anything) with every known/recognisable secret replaced. """
    s = str(text)
    for secret in _registered:
        s = s.replace(secret, REDACTED)
    return _TELEGRAM_TOKEN.sub(lambda m: f"{m.group(1)}:{REDACTED}", s)


class RedactingFilter(logging.Filter):
    """ Redacts the fully formatted message of every record passing through a handler. """

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            record.msg = redact_secrets(record.getMessage())
            record.args = None
        except Exception:
            pass  # never let redaction drop a log line
        return True


class RedactingStream:
    """ File-like wrapper redacting everything written through it; all other attributes delegate. """

    def __init__(self, stream):
        self._stream = stream

    def write(self, s):
        return self._stream.write(redact_secrets(s))

    def writelines(self, lines):
        for line in lines:
            self.write(line)

    def __getattr__(self, name):
        return getattr(self._stream, name)


def install_stream_redaction() -> None:
    """ Idempotently wrap sys.stdout/sys.stderr and add RedactingFilter to the root logger's handlers. """
    if not isinstance(sys.stdout, RedactingStream):
        sys.stdout = RedactingStream(sys.stdout)
    if not isinstance(sys.stderr, RedactingStream):
        sys.stderr = RedactingStream(sys.stderr)
    root = logging.getLogger()
    if not any(isinstance(f, RedactingFilter) for f in root.filters):
        root.addFilter(RedactingFilter())
    for handler in root.handlers:
        if not any(isinstance(f, RedactingFilter) for f in handler.filters):
            handler.addFilter(RedactingFilter())
