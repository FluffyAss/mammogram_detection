import os
import sys

def count_training_data():
    base_dir = r"C:\Users\APIN\PycharmProjects\mag_mammogram_detection\data\processed\clean_full_dataset_512\train"
    if not os.path.exists(base_dir):
        print(f"Error: Directory not found: {base_dir}")
        return

    print("Counting files in training data:")
    for cls in os.listdir(base_dir):
        cls_path = os.path.join(base_dir, cls)
        if os.path.isdir(cls_path):
            count = len([f for f in os.listdir(cls_path) if f.lower().endswith('.png')])
            print(f"  {cls}: {count} images")

if __name__ == "__main__":
    count_training_data()
