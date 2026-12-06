"""Typed exception hierarchy for AssemblyLens."""

from __future__ import annotations


class AssemblyLensError(Exception):
    """Base exception for all AssemblyLens errors."""


class ConfigError(AssemblyLensError):
    """Raised when configuration loading or validation fails."""


class DataDiscoveryError(AssemblyLensError):
    """Raised when dataset auto-discovery fails to locate valid case files."""


class MissingFileError(AssemblyLensError, FileNotFoundError):
    """Raised when a required input file (real, CAD, mask, or JSON) is missing."""


class InvalidMaskError(AssemblyLensError):
    """Raised when a mask image cannot be decoded or has unsupported shape/dtype."""


class EmptyMaskError(InvalidMaskError):
    """Raised when a mask contains no non-zero foreground stencil pixels."""


class MaskJsonMismatchError(AssemblyLensError):
    """Raised when JSON part definitions are malformed or do not match mask values."""


class RegistrationError(AssemblyLensError):
    """Raised when image registration fails critically."""


class ScoringError(AssemblyLensError):
    """Raised when feature extraction or scoring encounters invalid inputs."""
