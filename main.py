from app.core.logger import logger

from app.data.dataset_manager import DatasetManager
from app.data.loader import DataLoader

from app.agents.profiler_agent import DatasetProfilerAgent
from app.agents.planner_agent import PlanningAgent
from app.agents.feature_engineering_agent import FeatureEngineeringAgent
from app.agents.preprocessing_agent import PreprocessingAgent
from app.agents.model_training_agent import ModelTrainingAgent
from app.agents.model_selection_agent import ModelSelectionAgent


logger.info("=" * 60)
logger.info("Application Started")
logger.info("=" * 60)

print("\n🚀 Autonomous Credit Risk Agent\n")

# ==========================================================
# STEP 1 - Download Dataset
# ==========================================================

manager = DatasetManager()

dataset_path = manager.download_home_credit()

# ==========================================================
# STEP 2 - Load Dataset
# ==========================================================

loader = DataLoader(dataset_path)

df = loader.load_data()

# ==========================================================
# STEP 3 - Profile Dataset
# ==========================================================

profiler = DatasetProfilerAgent(df)

profile = profiler.profile()

# ==========================================================
# STEP 4 - Planning Agent
# ==========================================================

planner = PlanningAgent(
    target_column="TARGET",
    numerical_columns=profile["numerical_columns"],
    categorical_columns=profile["categorical_columns"],
    missing_columns=profile["missing_columns"],
)

plan = planner.generate_plan()

planner.display_plan(plan)

# ==========================================================
# STEP 5 - Feature Engineering Agent
# ==========================================================

feature_agent = FeatureEngineeringAgent(df)

feature_agent.analyze()

# ==========================================================
# STEP 6 - Preprocessing Agent
# ==========================================================

preprocessing_agent = PreprocessingAgent(df)

X, y, preprocessor = preprocessing_agent.preprocess()

# ==========================================================
# STEP 7 - Train/Test Split
# ==========================================================

training_agent = ModelTrainingAgent()

X_train, X_test, y_train, y_test = training_agent.split(X, y)

# ==========================================================
# STEP 8 - Train XGBoost
# ==========================================================

model_selector = ModelSelectionAgent(
    preprocessor,
    X_train,
    X_test,
    y_train,
    y_test,
)

best_model = model_selector.train_models()

logger.info("=" * 60)
logger.info("Application Finished Successfully")
logger.info("=" * 60)