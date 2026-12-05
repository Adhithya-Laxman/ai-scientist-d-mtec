"""Versioned execution source inventory; dashboard code lives outside these packages."""
from .storage import file_hash

VERSION = 2


def execution_sources(source, packages=('ai_scientist', 'ai_scientist_harness')):
    return {str(path.relative_to(source)): file_hash(path)
            for package in packages for path in sorted((source/package).rglob('*.py'))}
