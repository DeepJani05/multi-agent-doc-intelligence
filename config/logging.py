"""Structured logging with optional Azure Application Insights export.

Uses python-json-logger for machine-parseable logs everywhere. When an
Application Insights connection string is configured, opencensus ships
logs + traces + custom metrics to App Insights for distributed tracing.
"""
from __future__ import annotations

import logging
import sys

from pythonjsonlogger import jsonlogger

from config.settings import settings


def configure_logging() -> None:
    """Idempotent root-logger setup. Call once at process start."""
    root = logging.getLogger()
    if getattr(root, "_configured", False):
        return

    handler = logging.StreamHandler(sys.stdout)
    fmt = jsonlogger.JsonFormatter(
        "%(asctime)s %(levelname)s %(name)s %(message)s",
        rename_fields={"levelname": "level", "asctime": "timestamp"},
    )
    handler.setFormatter(fmt)
    root.addHandler(handler)
    root.setLevel(settings.log_level)

    # Optional: ship to Azure Application Insights
    if settings.application_insights_connection_string:
        try:
            from opencensus.ext.azure.log_exporter import AzureLogHandler

            azure_handler = AzureLogHandler(
                connection_string=settings.application_insights_connection_string
            )
            azure_handler.setFormatter(fmt)
            root.addHandler(azure_handler)
        except ImportError:  # pragma: no cover
            root.warning("opencensus not installed; App Insights export disabled")

    root._configured = True  # type: ignore[attr-defined]
