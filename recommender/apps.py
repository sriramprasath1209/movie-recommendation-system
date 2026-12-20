"""AppConfig that launches background model loading once per serving process."""

from __future__ import annotations

import logging
import os
import sys

from django.apps import AppConfig

logger = logging.getLogger(__name__)

_NON_SERVING_COMMANDS = {
    "collectstatic",
    "check",
    "makemigrations",
    "migrate",
    "shell",
    "showmigrations",
    "test",
    "compilemessages",
    "dumpdata",
    "loaddata",
}


def _should_start_loader() -> bool:
    """Guard background loading against autoreloader parent processes and CLI commands."""
    if os.environ.get("DISABLE_AUTO_MODEL_LOAD", "").lower() in {"1", "true", "yes"}:
        return False

    argv = sys.argv
    if any(cmd in argv for cmd in _NON_SERVING_COMMANDS):
        return False

    if "pytest" in os.path.basename(argv[0]).lower() or "PYTEST_CURRENT_TEST" in os.environ:
        return False

    # When running `manage.py runserver` with autoreload enabled, Django invokes
    # ready() in both the watcher parent process and the serving child process.
    is_runserver = len(argv) >= 2 and argv[1] == "runserver"
    uses_noreload = "--noreload" in argv
    if is_runserver and not uses_noreload and os.environ.get("RUN_MAIN") != "true":
        return False

    return True


class RecommenderConfig(AppConfig):
    """Configuration for the recommender Django application."""

    default_auto_field = "django.db.models.BigAutoField"
    name = "recommender"

    def ready(self) -> None:
        if not _should_start_loader():
            logger.debug("Skipping automatic background model loading for this process.")
            return

        from recommender.engine import get_recommender

        recommender = get_recommender()
        recommender.start_background_load()
