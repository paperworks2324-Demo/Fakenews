"""
=========================================================
Project : MDD-MI-LAPINN
Version : 2.0
=========================================================
Medical Deepfake Detection using Improved Unscented
Particle Filter and Lightweight Attention-Based
Physics-Informed Neural Network
=========================================================
"""

import os

# =========================================================
# PROJECT INFORMATION
# =========================================================

PROJECT_NAME = "MDD-MI-LAPINN"

VERSION = "2.0"


# =========================================================
# IMAGE SETTINGS
# =========================================================

IMAGE_HEIGHT = 224

IMAGE_WIDTH = 224

CHANNELS = 3

INPUT_SHAPE = (
    IMAGE_HEIGHT,
    IMAGE_WIDTH,
    CHANNELS
)

# =========================================================
# TRAINING SETTINGS
# =========================================================

##############################################################
# TRAINING
##############################################################

# ===========================
# Training (Version 3.0)
# ===========================

BATCH_SIZE = 16

EPOCHS = 80

LEARNING_RATE = 1e-4

FINE_TUNE_LR = 1e-5

BACKBONE_TRAINABLE = True

IMAGE_HEIGHT = 224

IMAGE_WIDTH = 224

INPUT_SHAPE = (
    IMAGE_HEIGHT,
    IMAGE_WIDTH,
    3
)

# =========================================================
# MODEL SETTINGS
# =========================================================

BACKBONE = "EfficientNetB0"

ATTENTION = "CBAM"

LOSS_FUNCTION = "Physics Loss"

OPTIMIZER = "Adam"

# =========================================================
# DATASET PATHS
# =========================================================

BASE_DIR = os.getcwd()

DATASET_DIR = os.path.join(
    BASE_DIR,
    "dataset"
)

RAW_DATASET = os.path.join(
    DATASET_DIR,
    "raw"
)


PROCESSED_DATASET = os.path.join(
    DATASET_DIR,
    "processed"
)

TRAIN_DATASET = os.path.join(
    DATASET_DIR,
    "train"
)

VALIDATION_DATASET = os.path.join(
    DATASET_DIR,
    "val"
)

TEST_DATASET = os.path.join(
    DATASET_DIR,
    "test"
)

# =========================================================
# OUTPUT DIRECTORIES
# =========================================================

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "outputs"
)

MODEL_DIR = os.path.join(
    OUTPUT_DIR,
    "models"
)

GRAPH_DIR = os.path.join(
    OUTPUT_DIR,
    "graphs"
)

REPORT_DIR = os.path.join(
    OUTPUT_DIR,
    "reports"
)

LOG_DIR = os.path.join(
    OUTPUT_DIR,
    "logs"
)

# =========================================================
# ASSETS
# =========================================================

ASSET_DIR = os.path.join(
    BASE_DIR,
    "assets"
)

HOME_BANNER = os.path.join(
    ASSET_DIR,
    "home_banner.png"
)

ARCHITECTURE_IMAGE = os.path.join(
    ASSET_DIR,
    "lapinn_architecture.png"
)

# =========================================================
# MODEL FILES
# =========================================================

MODEL_FILE = os.path.join(
    MODEL_DIR,
    "lapinn.keras"
)

BEST_MODEL = os.path.join(
    MODEL_DIR,
    "lapinn_best.keras"
)

# =========================================================
# REPORT FILES
# =========================================================

PDF_REPORT = os.path.join(
    REPORT_DIR,
    "MDD_MI_LAPINN_Report.pdf"
)

EXCEL_REPORT = os.path.join(
    REPORT_DIR,
    "MDD_MI_LAPINN_Results.xlsx"
)

CSV_REPORT = os.path.join(
    REPORT_DIR,
    "metrics.csv"
)

# =========================================================
# PERFORMANCE METRICS
# =========================================================

METRICS = [

    "Accuracy",

    "Precision",

    "Recall",

    "Specificity",

    "Sensitivity",

    "F1 Score",

    "AUC",

    "MCC"

]

# =========================================================
# AUTO CREATE DIRECTORIES
# =========================================================

directories = [

    DATASET_DIR,

    RAW_DATASET,
 
    PROCESSED_DATASET,

    TRAIN_DATASET,

    VALIDATION_DATASET,

    TEST_DATASET,

    OUTPUT_DIR,

    MODEL_DIR,

    GRAPH_DIR,

    REPORT_DIR,

    LOG_DIR,

    ASSET_DIR

]

for folder in directories:

    os.makedirs(folder, exist_ok=True)

print("Project folders verified.")


###########################################################
# MODEL HYPERPARAMETERS
###########################################################

DENSE_1_UNITS = 512
DENSE_2_UNITS = 256

DROPOUT_1 = 0.50
DROPOUT_2 = 0.30

BACKBONE_TRAINABLE = True

NUM_CLASSES = 1

CLASSIFICATION_ACTIVATION = "sigmoid"