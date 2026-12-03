"""Repository-specific exceptions."""


class ClipUnlearningError(RuntimeError):
    """Base class for expected pipeline failures."""


class ConfigError(ClipUnlearningError):
    """Configuration is missing or invalid."""


class DataError(ClipUnlearningError):
    """Dataset or class index validation failed."""


class ManifestError(ClipUnlearningError):
    """Manifest sampling or audit failed."""


class EvaluationError(ClipUnlearningError):
    """Evaluation inputs or provenance are inconsistent."""
