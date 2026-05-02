from __future__ import annotations


class DimensionError(ValueError):
    pass


class ShapeMismatchError(Exception):
    pass


class DuplicateFileError(ValueError):
    pass


class InconsistentFileError(ValueError):
    pass


class NonPositiveStdError(ValueError):
    pass
