import os
import logging

# --- Application Metadata ---
APP_NAME = "Sparcnyx"
APP_VERSION = "1.2.0"
APP_AUTHOR = "Team404 (Soham Panchal, Megh Raval, Raj Pandya)"
APP_DATE = "October 11, 2025"
APP_DESCRIPTION = "Advanced LIBS Analysis Suite for comprehensive spectral data processing."
APP_ORG_NAME = "Team404"
APP_ORG_DOMAIN = "sparcnyx.com" # Placeholder, update with actual domain if available

# --- Paths and Directories ---
# Base directory of the application, used to construct absolute paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Data storage directories
DEFAULT_PROJECT_DIR_NAME = "Sparcnyx_Projects"
DEFAULT_DATA_DIR = os.path.join(BASE_DIR, "data")
DEFAULT_LIBS_DBS_DIR = os.path.join(DEFAULT_DATA_DIR, "libs_dbs")
NIST_LIBS_CACHE_DB_NAME = "nist_libs_cache.db"
NIST_LIBS_CACHE_DB_PATH = os.path.join(DEFAULT_LIBS_DBS_DIR, NIST_LIBS_CACHE_DB_NAME)

# Resources directories
RESOURCES_DIR = os.path.join(BASE_DIR, "resources")
ICONS_DIR = os.path.join(RESOURCES_DIR, "icons")
STYLESHEETS_DIR = os.path.join(RESOURCES_DIR, "stylesheets")
TRANSLATIONS_DIR = os.path.join(RESOURCES_DIR, "translations")

# Logging configuration
LOG_DIR = os.path.join(BASE_DIR, "logs")
DEFAULT_LOG_FILE = os.path.join(LOG_DIR, f"{APP_NAME.lower()}.log")
MAX_LOG_FILE_SIZE_MB = 10  # Max size for a log file before rotation (in MB)
MAX_LOG_FILE_COUNT = 5     # Number of backup log files to keep
LOG_LEVEL = logging.INFO   # Default logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)

# --- UI Settings ---
DEFAULT_THEME = "dark" # Options: "dark", "light"
DEFAULT_PLOT_DPI = 100
DEFAULT_LINE_COLOR = "#007acc" # A professional blue for plots
DEFAULT_PEAK_COLOR = "#ff4c4c" # A distinct red for peaks
DEFAULT_FIT_COLOR = "#28a745"  # A vibrant green for fits
DEFAULT_RESIDUAL_COLOR = "#ffc107" # A warning yellow for residuals
DEFAULT_GRID_COLOR = "#505050"
DEFAULT_BG_COLOR_DARK = "#2e2e2e"
DEFAULT_BG_COLOR_LIGHT = "#f0f0f0"

# --- API Keys and Endpoints ---
# Placeholder for NIST LIBS API URL. DustPy handles the actual API calls internally,
# but if a direct endpoint or API key were needed, they would go here.
NIST_LIBS_API_BASE_URL = "https://physics.nist.gov/cgi-bin/ASD/getver.cgi" # Example

# --- Preprocessing Defaults ---
# Baseline Correction - Asymmetric Least Squares (ALS)
DEFAULT_ALS_ASYMMETRY = 0.05  # p
DEFAULT_ALS_SMOOTHNESS = 1e6  # lambda

# Baseline Correction - Polynomial Fit
DEFAULT_POLYNOMIAL_ORDER = 1

# Smoothing - Savitzky-Golay
DEFAULT_SG_WINDOW_LENGTH = 11 # Must be odd
DEFAULT_SG_POLYNOMIAL_ORDER = 3

# Smoothing - Moving Average
DEFAULT_MA_WINDOW_LENGTH = 5  # Must be odd

# Smoothing - Median Filter
DEFAULT_MEDIAN_WINDOW_LENGTH = 5 # Must be odd

# Smoothing - Gaussian Filter
DEFAULT_GAUSSIAN_SIGMA = 2.0

# --- Peak Finding Defaults ---
DEFAULT_PEAK_HEIGHT = 0.1     # Relative to max intensity
DEFAULT_PEAK_PROMINENCE = 0.05 # Relative to max intensity
DEFAULT_PEAK_WIDTH = 5        # In data points

# --- Peak Fitting Defaults ---
DEFAULT_FIT_TOLERANCE_WAVELENGTH = 0.02 # Wavelength tolerance for elemental identification (nm)
DEFAULT_FIT_MAX_ITERATIONS = 1000 # Max iterations for non-linear least squares

# Automated Peak Fitting - Chi-Squared Ranking
DEFAULT_AUTO_FIT_MIN_PEAKS = 1
DEFAULT_AUTO_FIT_MAX_PEAKS = 3
DEFAULT_AUTO_FIT_MODEL_TYPES = ["Gaussian", "Lorentzian", "Pseudo-Voigt"]
DEFAULT_AUTO_FIT_UNCERTAINTY_METHOD = "Estimate from Noise Floor"

# --- Automated Preprocessing Defaults ---
DEFAULT_AUTO_PREPROCESSING_W_SNR = 0.4
DEFAULT_AUTO_PREPROCESSING_W_FIT = 0.3
DEFAULT_AUTO_PREPROCESSING_W_SHARP = 0.2
DEFAULT_AUTO_PREPROCESSING_W_DENOISE = 0.1

# --- Chemometrics Defaults ---
DEFAULT_PCA_N_COMPONENTS = 2
DEFAULT_PLSDA_N_COMPONENTS = 2
DEFAULT_LDA_N_COMPONENTS = 2
DEFAULT_SVM_KERNEL = 'rbf'
DEFAULT_SVM_C = 1.0
DEFAULT_SVM_GAMMA = 'scale'
DEFAULT_ANN_HIDDEN_LAYER_SIZES = (100,)
DEFAULT_ANN_ACTIVATION = 'relu'

# --- Performance Settings ---
UI_UPDATE_DELAY_MS = 500 # Configurable delay for UI updates to prevent rapid, distracting redraws

# Ensure log directory exists
os.makedirs(LOG_DIR, exist_ok=True)
os.makedirs(DEFAULT_LIBS_DBS_DIR, exist_ok=True)


# --- Example of how to access these settings ---
if __name__ == "__main__":
    print(f"Application Name: {APP_NAME}")
    print(f"Application Version: {APP_VERSION}")
    print(f"Default Log File: {DEFAULT_LOG_FILE}")
    print(f"Default Theme: {DEFAULT_THEME}")
    print(f"NIST LIBS Cache Path: {NIST_LIBS_CACHE_DB_PATH}")
    print(f"Default Savitzky-Golay Window Length: {DEFAULT_SG_WINDOW_LENGTH}")