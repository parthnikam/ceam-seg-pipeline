from pathlib import Path
import shutil

# 1. Define your source and destination folders
source_folder = Path("../public/gocart_extract/allnew/images/right")
destination_folder = Path("../public/gocart_extract/allnew/images/right_shortened")

# 2. Define which file extensions count as images (case-insensitive)
image_extensions = {".jpg", ".jpeg", ".png", ".gif", ".bmp", ".webp", ".tiff"}

# 3. Create the destination folder if it doesn't already exist
destination_folder.mkdir(parents=True, exist_ok=True)

# 4. Find all image files and sort them alphabetically for consistent ordering
image_files = sorted([
    file for file in source_folder.iterdir()
    if file.is_file() and file.suffix.lower() in image_extensions
])

# 5. Select every 10th image using list slicing [::10] and copy it
# Note: [::10] grabs index 0 (1st image), 10 (11th image), 20 (21st image), etc.
# Use [9::10] if you want index 9 (10th image), 19 (20th image), etc.
selected_images = image_files[::10]

for image in selected_images:
    shutil.copy2(image, destination_folder / image.name)
    print(f"Copied: {image.name}")

print(f"\nDone! Copied {len(selected_images)} out of {len(image_files)} images.")
