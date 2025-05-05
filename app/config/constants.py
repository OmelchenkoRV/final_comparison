# app/config/constants.py
from typing import Tuple

"""
Central configuration of all tunable hyper‑parameters and constants for the service‑package optimizer.
Edit here to fine‑tune the behavior.
"""

# === MOPSO hyperparameters ===
NUM_PARTICLES = 50                               # swarm size
MAX_ITER = 10                                   # iterations per optimization run
BOUNDS: Tuple[float, float] = (0.0, 1.0)         # lower/upper bounds for position
C1 = 2.0
C2 = 2.0
INERTIA_WEIGHT_MAX = 0.9
INERTIA_WEIGHT_MIN = 0.4
VELOCITY_CLIP = 0.5  # or whatever value you want

# cognitive (c1) and social (c2) coefficients ranges
COGNITIVE_COEFF_MIN = 1.2
COGNITIVE_COEFF_MAX = 1.8
SOCIAL_COEFF_MIN = 1.2
SOCIAL_COEFF_MAX = 1.8

# velocity clipping
VELOCITY_CLIP = 0.1

# default discount upper bound
DEFAULT_DISCOUNT_UPPER = 0.1  # 10%

# resource‑constraint multiplier for MOPSO
RESOURCE_CONSTRAINT_MULTIPLIER = 5.0

# repair heuristic: top percent of services to select when none chosen
TOP_SELECTION_PERCENT = 0.2   # 20%

# === Plot settings ===
FIG_SIZE = (10, 6)           # default figure size

# === Endpoint defaults ===
DEFAULT_NUM_PROVIDERS = 3
DEFAULT_NUM_PARTICLES = NUM_PARTICLES
DEFAULT_MAX_ITER = MAX_ITER

# === Provider range configuration ===
PROVIDER_RANGE = [2, 3, 4, 5, 6, 7]  # Range of providers to test (added 7 for requested test case)
DEFAULT_PROVIDER_RANGE = PROVIDER_RANGE  # For backward compatibility

# === Test configuration ===
EXPECTED_SERVICES_COUNT = 4  # Expected number of services in test data