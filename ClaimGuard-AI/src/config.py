from pathlib import Path

SEED = 42
ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
DATA_EXTERNAL = ROOT / "data" / "external"
MODELS_DIR = ROOT / "models"
FIG_DIR = ROOT / "reports" / "figures"
RESULTS_DIR = ROOT / "reports" / "results"
RAW_CSV_NAME = "fraud_oracle.csv"
TARGET_COL = "FraudFound_P"
POLICY_ID_COL = "PolicyNumber"
REP_NUMBER_COL = "RepNumber"
CONFORMAL_ALPHA = 0.10
TEST_SIZE = 0.20
VAL_SIZE = 0.20
VAL_A_FRACTION = 0.50
CV_FOLDS = 5
CLASS_NAMES = {0: "Legitimate", 1: "Fraud Risk"}

IDENTIFIER_COLS = [POLICY_ID_COL, "RepNumber"]
RETROSPECTIVE_ONLY = [
    "PoliceReportFiled", "WitnessPresent", "NumberOfSuppliments",
    "AddressChange_Claim", "Fault",
]
SENSITIVE_COLS = ["Sex", "Age", "MaritalStatus", "AgeOfPolicyHolder"]
EARLY_FEATURES = [
    "Month", "WeekOfMonth", "DayOfWeek", "Make", "AccidentArea",
    "DayOfWeekClaimed", "MonthClaimed", "WeekOfMonthClaimed",
    "PolicyType", "VehicleCategory", "VehiclePrice",
    "Deductible", "DriverRating", "Days_Policy_Accident",
    "Days_Policy_Claim", "PastNumberOfClaims", "AgeOfVehicle",
    "AgentType", "NumberOfCars", "Year", "BasePolicy",
]

def ensure_dirs():
    for path in (DATA_RAW, DATA_PROCESSED, DATA_EXTERNAL, MODELS_DIR, FIG_DIR, RESULTS_DIR):
        path.mkdir(parents=True, exist_ok=True)
