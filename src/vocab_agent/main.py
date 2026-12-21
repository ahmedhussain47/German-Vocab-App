"""Command-line interface for the German B2 vocabulary agent."""

from __future__ import annotations

import argparse
import logging
import subprocess
import sys
from datetime import datetime
from logging.handlers import RotatingFileHandler

from vocab_agent.agent import VocabularyAgent
from vocab_agent.config import Config, ConfigError, load_config
from vocab_agent.scheduler import SingleInstanceLock
from vocab_agent.telegram_sender import SendOutcome


class RedactingFilter(logging.Filter):
    """Replace any configured secret that appears in a log record with ***."""

    def __init__(self, secrets: list[str]):
        super().__init__()
        self.secrets = [s for s in secrets if s and len(s) >= 6]

    def redact(self, text: str) -> str:
        for s in self.secrets:
            text = text.replace(s, "***")
        return text

    def filter(self, record: logging.LogRecord) -> bool:
        if self.secrets:
            msg = record.getMessage()
            redacted = self.redact(msg)
            if record.exc_info:
                formatted = logging.Formatter().formatException(record.exc_info)
                redacted += "\n" + self.redact(formatted)
                record.exc_info = None
                record.exc_text = None
            if redacted != msg or record.args:
                record.msg, record.args = redacted, None
        return True


def setup_logging(config: Config, verbose: bool = False, log_file: bool = False) -> None:
    root = logging.getLogger()
    for h in list(root.handlers):
        root.removeHandler(h)
    root.setLevel(logging.DEBUG if verbose else logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(name)s: %(message)s")
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]
    if log_file:
        path = config.database_file.parent / "vocab_agent.log"
        path.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(
            RotatingFileHandler(path, maxBytes=1_000_000, backupCount=3, encoding="utf-8")
        )
    redactor = RedactingFilter(config.secrets())
    for h in handlers:
        h.setFormatter(fmt)
        h.addFilter(redactor)
        root.addHandler(h)
    # httpx logs full request URLs at INFO, and Telegram URLs contain the bot token.
    for noisy in ("httpx", "httpx2", "httpcore", "telegram", "openai", "apscheduler.executors"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def _fmt(dt: datetime | None, config: Config) -> str:
    if dt is None:
        return "none"
    return dt.astimezone(config.tz).strftime("%a %Y-%m-%d %H:%M %Z")


def cmd_start(agent: VocabularyAgent, _args: argparse.Namespace) -> int:
    problems = agent.preflight()
    if problems:
        print("Cannot start:")
        for p in problems:
            print(f"  - {p}")
        return 2
    try:
        agent.run()
    except RuntimeError as e:
        print(f"ERROR: {e}")
        return 1
    return 0


def cmd_send_now(agent: VocabularyAgent, _args: argparse.Namespace) -> int:
    """Send the next queued vocabulary item immediately (counts toward today's limit)."""
    if not _service_running(agent.config):
        agent.db.recover_interrupted_sends()
    result, record = agent.deliver_next()
    if result.outcome == SendOutcome.OK:
        print(f"SENT: {record.german if record else '?'} (Telegram message id {result.message_id})")
        return 0
    print(f"NOT SENT ({result.outcome}): {result.error}")
    return 1


def cmd_tick(agent: VocabularyAgent, args: argparse.Namespace) -> int:
    """One scheduled run: at most one delivery, then exit (for GitHub Actions / cron)."""
    lock = SingleInstanceLock(agent.config.lock_file)
    if not lock.acquire():
        print("SKIPPED: another sender (vocab-agent start) holds the lock on this machine")
        return 0
    try:
        before_send = None
        if args.checkpoint:

            def before_send() -> bool:
                agent.db.flush()
                logging.info("Persisting pre-send state: %s", args.checkpoint)
                rc = subprocess.run(args.checkpoint, shell=True, check=False).returncode
                if rc != 0:
                    logging.error("Pre-send checkpoint failed (exit %s); not sending", rc)
                return rc == 0

        result = agent.tick(before_send=before_send)
        pattern = agent.pattern_tick(before_send=before_send)
        try:
            agent.write_widget_feed(agent.config.database_file.parent / "widget.json")
        except Exception:
            logging.exception("Could not write the widget feed")
        agent.db.flush()
    finally:
        lock.release()
    print(f"{result.action.upper()}: {result.reason}")
    print(f"PATTERNS {pattern.action.upper()}: {pattern.reason}")
    return max(result.exit_code, pattern.exit_code)


def cmd_today(agent: VocabularyAgent, _args: argparse.Namespace) -> int:
    print(f"Delivered today: {agent.delivered_today()}/{agent.config.daily_word_limit}")
    return 0


def _service_running(config: Config) -> bool:
    return SingleInstanceLock(config.lock_file).is_held_elsewhere()


def cmd_next(agent: VocabularyAgent, _args: argparse.Namespace) -> int:
    running = _service_running(agent.config)
    stored = agent.db.get_state("next_delivery_at")
    if running and stored:
        print(
            f"Service running. Next notification: {_fmt(datetime.fromisoformat(stored), agent.config)}"
        )
    else:
        computed = agent.next_slot(allow_immediate=True)
        state = "running" if running else "NOT running"
        print(f"Service {state}. Next eligible slot: {_fmt(computed, agent.config)}")
    return 0


def cmd_queue(agent: VocabularyAgent, _args: argparse.Namespace) -> int:
    s = agent.db.queue_stats(agent.now().date(), agent.config.tz)
    cfg = agent.config
    print(f"Queued (pending):  {s.pending}  (refill below {cfg.queue_refill_threshold})")
    print(f"Delivered today:   {s.delivered_today}/{cfg.daily_word_limit}")
    print(f"Delivered total:   {s.delivered_total}")
    print(f"Failed / uncertain: {s.failed} / {s.uncertain}")
    if s.by_category:
        print("Queued by category: " + ", ".join(f"{k}={v}" for k, v in s.by_category.items()))
    return 0


def cmd_generate(agent: VocabularyAgent, args: argparse.Namespace) -> int:
    added = agent.refill_queue(max_requests=args.batches, force=True)
    print(f"Added {added} new items to the queue")
    return 0 if added else 1


def cmd_test_llm(agent: VocabularyAgent, _args: argparse.Namespace) -> int:
    cfg = agent.config
    print(f"Provider: {cfg.llm_base_url}")
    print(f"Model:    {cfg.llm_model}")
    if cfg.llm_fallback_models:
        print(f"Fallback: {', '.join(cfg.llm_fallback_models)}")
    if not cfg.llm_api_key.get_secret_value():
        print("FAIL  LLM_API_KEY is not set")
        return 1
    if key_problem := cfg.llm_key_problem():
        print(f"FAIL  {key_problem}")
        return 1
    try:
        results = agent.llm.check_connectivity()
    except ConfigError as e:
        print(f"FAIL  {e}")
        return 1
    ok = True
    for step, passed, detail in results:
        # A single model not answering is a warning; "At least one model answers" decides.
        informational = step.endswith(" answers") and not step.startswith("At least")
        if not informational:
            ok &= passed
        label = "OK  " if passed else ("WARN" if informational else "FAIL")
        print(f"{label}  {step}: {detail}")
    return 0 if ok else 1


def cmd_export(agent: VocabularyAgent, args: argparse.Namespace) -> int:
    n = agent.db.export_csv(args.output)
    print(f"Exported {n} rows to {args.output}")
    return 0


COMMANDS = {
    "start": (cmd_start, "Start the recurring notification service"),
    "send-now": (cmd_send_now, "Send the next queued item to Telegram now"),
    "tick": (cmd_tick, "One run: deliver at most one item if due, then exit"),
    "today": (cmd_today, "Show today's delivery count"),
    "next": (cmd_next, "Show the next scheduled notification"),
    "queue": (cmd_queue, "Show queue statistics"),
    "generate": (cmd_generate, "Generate vocabulary into the queue now"),
    "test-llm": (cmd_test_llm, "Test OpenRouter: key, model exists and is free, tiny request"),
    "export": (cmd_export, "Export full history to CSV"),
}


def create_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="vocab-agent", description="German B2 vocabulary via Telegram"
    )
    parser.add_argument("-v", "--verbose", action="store_true")
    parser.add_argument("--env", help="Path to .env file (default: ./.env)")
    sub = parser.add_subparsers(dest="command")
    for name, (_, help_text) in COMMANDS.items():
        p = sub.add_parser(name, help=help_text)
        if name == "export":
            p.add_argument("-o", "--output", default="vocabulary_history.csv")
        if name == "tick":
            p.add_argument(
                "--checkpoint",
                help="Shell command run after an item is claimed and before it is sent "
                "(e.g. commit+push the DB). If it fails, nothing is sent.",
            )
        if name == "generate":
            p.add_argument("--batches", type=int, default=1)
    return parser


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    parser = create_parser()
    args = parser.parse_args(argv)
    if not args.command:
        parser.print_help()
        return 0
    try:
        config = load_config(args.env)
    except ValueError as e:
        print(f"Configuration error: {e}")
        return 2
    setup_logging(config, args.verbose, log_file=args.command in ("start",))
    agent = VocabularyAgent(config)
    handler, _ = COMMANDS[args.command]
    return handler(agent, args)


if __name__ == "__main__":
    sys.exit(main())
