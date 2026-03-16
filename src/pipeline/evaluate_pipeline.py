import os
import sys

# Add project root
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.pipeline.predict_hybrid import HybridPredictor, evaluate_dataset

if __name__ == "__main__":
    print("Initializing HybridPredictor with Meta-Classifier...")
    predictor = HybridPredictor(model_type='clean', use_meta=True)
    print("Starting evaluation on test dataset...")
    evaluate_dataset(predictor)
