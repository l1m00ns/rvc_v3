"""Application-level exceptions."""

from __future__ import annotations


class AppError(Exception):
    """An error whose message can be shown to the user."""

    status_code = 400


class NotFoundError(AppError):
    status_code = 404


class ConflictError(AppError):
    status_code = 409


class JobCancelled(Exception):
    """Raised inside a worker when its cancellation flag is set."""
