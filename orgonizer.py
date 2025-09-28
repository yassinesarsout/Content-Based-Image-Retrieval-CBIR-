import os
import shutil
from pathlib import Path

path = r'C:\Users\yassi\Downloads\archive\Small Home Objects (SHO) Image Dataset'
target_dir = r"C:\Users\yassi\Downloads\images database"

for item in os.listdir(path):
    item_path = os.path.join(path, item)
    if os.path.isdir(item_path):
        color_folder = os.path.join(item_path, 'Color')
        for image in os.listdir(color_folder):
            original_file = Path(os.path.join(color_folder, image))
            name, ext = original_file.stem, original_file.suffix
            new_name = f"{name}{item}{ext}"
            new_file_path = Path(target_dir) / new_name

            # Rename and move
            shutil.copy(original_file, new_file_path)  # safer to use copy instead of move+rename at once

            