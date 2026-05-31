"""prism: reproducible analysis framework for the PRISM repurposing screen.

Core entry points are exposed at package level for convenience:

    from prism import get_config, set_seeds, setup_logging

Analysis modules are imported explicitly by name to avoid heavy top-level imports:

    from prism import io, qc, normalization, dose_response, biomarkers, modeling
"""

from prism.config import get_config, load_config  # noqa: F401
from prism.utils import set_seeds, setup_logging  # noqa: F401

__version__ = "0.1.0"
