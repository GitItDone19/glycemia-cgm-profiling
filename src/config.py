from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"

SEED = 42

PRE_MEAL_MIN = 30
POST_MEAL_MIN = 180
STEP_MIN = 5
BASELINE_WINDOW_MIN = 15
MAX_GAP_MIN = 30
MAX_MISSING_FRACTION = 0.2
MIN_GAP_NEXT_MEAL_MIN = 120
RETURN_TOLERANCE = 10.0
MIN_CARBS_G = 0.0

K_RANGE = list(range(2, 9))
SAKOE_CHIBA_RADIUS = 4
N_INIT = 3
MAX_ITER = 50

N_BOOTSTRAP = 100

STATUS_THRESHOLDS = (5.7, 6.5)
STATUS_LABELS = ("Normoglycémique", "Prédiabète", "DT2")

for d in (PROCESSED_DIR, RESULTS_DIR, FIGURES_DIR):
    d.mkdir(parents=True, exist_ok=True)
