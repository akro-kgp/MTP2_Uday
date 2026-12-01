# =====================================================================================
# CELL 5 (optional, Colab) — download the trained weights + metrics to your computer.
# Use this if the automatic download at the end of cell 4 was blocked, or to grab the zip after cell 3 only.
# Alternative without code: left sidebar -> Files (folder icon) -> mtp3 -> right-click mtp3_out.zip -> Download.
# Nothing here touches Google Drive. Colab's disk is wiped when the runtime disconnects, so download before closing.
# =====================================================================================
import shutil
from pathlib import Path
from google.colab import files

BASE = Path("/content/mtp3")
zip_path = shutil.make_archive(str(BASE / "mtp3_out"), "zip", BASE / "out")  # re-zip so it is up to date
print(zip_path, f"{Path(zip_path).stat().st_size/1e6:.1f} MB")
files.download(zip_path)
