import os

# FORCE LEGACY KERAS
os.environ["TF_USE_LEGACY_KERAS"] = "1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2" 

import tensorflow as tf
import tf_keras as keras
import numpy as np

# Constants
MODEL_PATH = "Trained_Model.h5"
DATA_DIR = "RetinalOCT_Dataset"
TEST_DIR = os.path.join(DATA_DIR, "test")
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
CLASS_NAMES = ['CNV', 'DME', 'DRUSEN', 'NORMAL']

def evaluate():
    print(f"Loading model from {MODEL_PATH}...")
    try:
        model = keras.models.load_model(MODEL_PATH)
        print("Model loaded successfully.")
    except Exception as e:
        print(f"Error loading model: {e}")
        return

    print(f"\nLoading test data from {TEST_DIR}...")
    
    # Create test dataset
    test_ds = keras.utils.image_dataset_from_directory(
        TEST_DIR,
        labels="inferred",
        label_mode="int",
        class_names=CLASS_NAMES,
        color_mode="rgb",
        batch_size=BATCH_SIZE,
        image_size=IMG_SIZE,
        shuffle=False, # Important for correct evaluation
        seed=123,
    )

    # Preprocess matching training
    def preprocess(image, label):
        return keras.applications.mobilenet_v3.preprocess_input(image), label

    test_ds = test_ds.map(preprocess)

    print("\nRunning evaluation (Calculation)...")
    
    # Accumulate predictions
    y_true = []
    y_pred = []
    
    # Iterate over dataset
    for images, labels in test_ds:
        preds = model.predict(images, verbose=0)
        y_true.extend(labels.numpy())
        y_pred.extend(np.argmax(preds, axis=1))
        
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    
    # Calculate Accuracy
    accuracy = np.mean(y_true == y_pred)
    print(f"\nTest Accuracy: {accuracy*100:.2f}%")
    
    # Manual Confusion Matrix
    num_classes = len(CLASS_NAMES)
    cm = np.zeros((num_classes, num_classes), dtype=int)
    
    for t, p in zip(y_true, y_pred):
        cm[t][p] += 1
        
    print("\nConfusion Matrix (Rows=True, Cols=Predicted):")
    # Print Header
    print(f"{'':<10} " + " ".join([f"{c:<8}" for c in CLASS_NAMES]))
    
    for i, row in enumerate(cm):
        class_name = CLASS_NAMES[i]
        row_str = " ".join([f"{val:<8}" for val in row])
        print(f"{class_name:<10} {row_str}")
        
    # Per-Class Accuracy
    print("\nPer-Class Accuracy:")
    for i in range(num_classes):
        total = np.sum(cm[i])
        correct = cm[i][i]
        acc = (correct / total) * 100 if total > 0 else 0.0
        print(f"{CLASS_NAMES[i]:<10}: {acc:.2f}% ({correct}/{total})")

if __name__ == "__main__":
    evaluate()
