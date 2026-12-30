"""Expected service errors with safe, user-facing messages."""


class ResourceNotFound(KeyError):
    """A caller-specified paper, block, or conversation does not exist."""


class InvalidAIRequest(ValueError):
    """The request is syntactically valid but cannot be carried out."""
