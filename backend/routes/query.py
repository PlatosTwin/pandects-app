"""Catch filters copied from related endpoints without rejecting unrelated URL keys."""

from flask import abort, request


def reject_unsupported_params(**guidance: str) -> None:
    errors = [f"{key}: {message}" for key, message in guidance.items() if key in request.args]
    if errors:
        abort(422, description=" ".join(errors))
