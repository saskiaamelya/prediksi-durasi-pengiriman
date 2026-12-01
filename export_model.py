"""Jalankan di Google Colab setelah cell training best_model selesai.

Cara menjalankan dari cell Colab:
    exec(open('export_model.py', encoding='utf-8').read(), globals())

Pastikan app.py dan requirements.txt berada di direktori kerja Colab.
Script ini membuat model.pkl, mengunci versi library, lalu mengunduh ZIP
berisi tiga file siap diunggah ke hosting: app.py, requirements.txt, model.pkl.
"""

from pathlib import Path
import importlib.metadata as metadata
import zipfile

if "best_model" not in globals():
    raise RuntimeError(
        "Variabel best_model belum tersedia. Jalankan cell 21.3 "
        "(melatih model terbaik) di notebook terlebih dahulu."
    )

required_files = [Path("app.py"), Path("requirements.txt")]
missing = [str(path) for path in required_files if not path.exists()]
if missing:
    raise FileNotFoundError(
        "File berikut belum ada di direktori kerja Colab: " + ", ".join(missing)
    )

try:
    import joblib
    import numpy
    import pandas
    import scipy
    import sklearn
except ImportError as error:
    raise RuntimeError("Library model belum lengkap di runtime Colab.") from error

# Simpan pipeline lengkap: preprocessing + encoder + scaler + Random Forest.
joblib.dump(best_model, "model.pkl", compress=3)

# Pin versi library inti agar kompatibel dengan model hasil training.
versions = {
    "numpy": metadata.version("numpy"),
    "pandas": metadata.version("pandas"),
    "scikit-learn": metadata.version("scikit-learn"),
    "scipy": metadata.version("scipy"),
    "joblib": metadata.version("joblib"),
}

requirements = [
    "streamlit>=1.36.0,<2.0",
    *(f"{package}=={version}" for package, version in versions.items()),
]
Path("requirements.txt").write_text("\n".join(requirements) + "\n", encoding="utf-8")

# Pastikan ketiga file siap hosting tersedia.
files_to_zip = ["app.py", "requirements.txt", "model.pkl"]
for filename in files_to_zip:
    if not Path(filename).is_file():
        raise FileNotFoundError(f"File {filename} gagal dibuat.")

zip_name = "deployment_files.zip"
with zipfile.ZipFile(zip_name, "w", compression=zipfile.ZIP_DEFLATED) as archive:
    for filename in files_to_zip:
        archive.write(filename, arcname=filename)

print("Berhasil membuat tiga file untuk hosting:")
for filename in files_to_zip:
    print(f" - {filename}")
print("Versi library yang dikunci:")
for package, version in versions.items():
    print(f" - {package}: {version}")
print(f"\nFile ZIP: {zip_name}")

# Download otomatis jika dijalankan di Google Colab.
try:
    from google.colab import files as colab_files
    colab_files.download(zip_name)
except ImportError:
    print("Bukan runtime Google Colab. ZIP tersimpan di direktori kerja.")
