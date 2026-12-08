import logging

from app.config.logging_config import configure_logging


def test_secrets_are_redacted_in_logs(capsys):
    configure_logging("INFO", ["AIza-super-secret"])
    logging.getLogger("t").info("calling with key %s", "AIza-super-secret")
    out = capsys.readouterr().out
    assert "AIza-super-secret" not in out
    assert "REDACTED" in out


def test_configure_logging_is_idempotent():
    configure_logging("INFO", [])
    configure_logging("DEBUG", [])
    names = [h.get_name() for h in logging.getLogger().handlers]
    assert names.count("research_assistant_console") == 1
