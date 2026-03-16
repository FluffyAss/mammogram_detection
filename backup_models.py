import os
import shutil

processed_dir = r"C:\Users\APIN\PycharmProjects\mag_mammogram_detection\data\processed"
files_to_backup = [
    ("classifier_best.pth", "classifier_ddsm_best.pth"),
    ("classifier_final.pth", "classifier_ddsm_final.pth"),
    ("unet_final.pth", "unet_ddsm_final.pth")
]

print(f"Backing up files in {processed_dir}...")
for src, dst in files_to_backup:
    src_path = os.path.join(processed_dir, src)
    dst_path = os.path.join(processed_dir, dst)
    
    if os.path.exists(src_path):
        try:
            shutil.copy2(src_path, dst_path)
            print(f"[OK] Copied {src} -> {dst}")
        except Exception as e:
            print(f"[ERR] Failed to copy {src}: {e}")
    else:
        print(f"[WARN] Source file not found: {src}")

print("Backup complete.")
