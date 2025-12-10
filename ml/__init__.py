"""ML modules for report generation."""

try:
    from .nlg_report import NLGReportGenerator
    __all__ = ['NLGReportGenerator']
except ImportError:
    # Graceful fallback if dependencies not installed yet
    __all__ = []

