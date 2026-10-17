"""Local preparation and reproducible model evaluation."""

__version__ = "0.1.0"


class PipelineError(ValueError):
    """A safe operational message containing neither document text nor credentials."""
