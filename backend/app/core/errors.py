"""Domain errors that map to HTTP responses. Raised by services; rendered by ``app.api.errors``."""

from __future__ import annotations


class ApiError(Exception):
    def __init__(self, status_code: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message


def not_found(entity: str, entity_id: str) -> ApiError:
    return ApiError(404, f"{entity}_not_found", f"{entity.capitalize()} {entity_id!r} does not exist.")
