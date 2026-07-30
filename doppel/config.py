import os

# Paths
DATA_DIR = os.environ.get("DOPPEL_DATA_DIR", os.path.join(os.path.dirname(__file__), "..", "data"))
COHORT_PATH = os.path.join(DATA_DIR, "cohort.npy")
CALIBRATION_PATH = os.path.join(DATA_DIR, "calibration.json")
DB_PATH = os.path.join(DATA_DIR, "faces.db")

# Model
INSIGHTFACE_MODEL = "buffalo_l"
INSIGHTFACE_DOWNLOAD_DIR = os.path.expanduser("~/.insightface")

# Quality gate thresholds
MIN_FACE_SIZE = 80
MIN_DET_SCORE = 0.5
MIN_BLUR_VARIANCE = 50.0
MAX_YAW_RATIO = 0.85
MIN_QUALITY_SCORE = 0.3

# Embedding
EMBEDDING_DIM = 512
EMBEDDING_DTYPE_SIZE = 4  # float32 bytes

# Decision thresholds (defaults, overridden by calibration.json)
VERIFY_THRESHOLD = 0.45
IDENTIFY_ASNORM_THRESHOLD = 1.5
AMBIGUOUS_MARGIN_RATIO = 0.1

# Platt scaling defaults (fallback)
PLATT_A = 1.0
PLATT_B = 0.0

# AS-norm
ASNORM_COHORT_SIZE = 1000
ASNORM_COHORT_MIN = 100

# API limits
MAX_IMAGE_SIZE_BYTES = 10 * 1024 * 1024
MAX_TOP_K = 50
DEFAULT_TOP_K = 5
DEFAULT_GALLERY = "default"

# Server
HOST = "0.0.0.0"
PORT = 8000
