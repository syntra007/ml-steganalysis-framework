# StegDetect – User Guide

This guide explains how to install, run and use StegDetect on Windows.
*(For your submission: add screenshots of each step where it says 📸.)*

---

## 1. Requirements

| Item | Needed |
|---|---|
| Operating system | Windows 10/11 (Linux/macOS also work) |
| Python | **3.12** recommended (3.10–3.12 supported) |
| GPU | Optional. NVIDIA GPU with CUDA (e.g. GTX 1650 4 GB) makes CNN training much faster |
| RAM | 8 GB minimum |
| Disk | About 16 GB free (Python environment + dataset + models) |

> **Note for this computer:** the existing Python 3.13 in `C:\Python313` is broken (its `Lib`
> folder is missing). Install a fresh Python 3.12 from https://www.python.org/downloads/
> and tick **"Add python.exe to PATH"** during installation. Afterwards `py -3.12 --version`
> should print `Python 3.12.x`.

---

## 2. Installation (one time)

Open **PowerShell** and run:

```powershell
cd C:\Users\acer\Downloads\Computing_Project

# 1. create a virtual environment inside the project folder
py -3.12 -m venv venv

# 2. activate it (the prompt will start with (venv))
venv\Scripts\activate
```
If PowerShell says *"running scripts is disabled"*, run this once and try again:
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`

```powershell
# 3. install PyTorch WITH GPU support (about 2.5 GB download)
pip install torch --index-url https://download.pytorch.org/whl/cu128

# 4. install the other libraries
pip install -r requirements.txt
```
If the PyTorch command fails, open https://pytorch.org/get-started/locally/, choose
*Stable / Windows / Pip / Python / CUDA 12.x* and use the command it shows.

### Check the installation 📸
```powershell
python main.py info
```
You should see all libraries with version numbers and a line like
`GPU (CUDA)  : NVIDIA GeForce GTX 1650`. If it says *not available*, the CPU-only
PyTorch was installed – repeat step 3.

### Run the automatic tests 📸
```powershell
pytest
```
All tests should show **passed**.

> Every time you open a new PowerShell window, first run
> `cd C:\Users\acer\Downloads\Computing_Project` and `venv\Scripts\activate`.

---

## 3. Get the dataset (BOSSbase 1.01)

1. Download **BOSSbase_1.01.zip** (about 1.6 GB) from the Binghamton DDE Lab:
   http://dde.binghamton.edu/download/ImageDB/BOSSbase_1.01.zip
2. Extract it to `C:\Users\acer\Downloads\Computing_Project\data\raw\`
   You should now have `data\raw\BOSSbase_1.01\` with 10,000 `.pgm` images.
3. After step 4 below, you may delete the zip file to save space.

*(Any folder of grayscale or colour images can be used instead of BOSSbase.)*

---

## 4. Build the datasets

### 4.1 Prepare cover (clean) images 📸
```powershell
python main.py prepare --source data\raw\BOSSbase_1.01
```
- Picks 4,000 random images (change with `--num`, `--num 0` = all 10,000)
- Converts them to 256×256 grayscale PNG in `data\cover\`
- Creates the train / validation / test split (70/15/15) in `data\splits.json`

### 4.2 Create stego images 📸
```powershell
python main.py make-stego
```
Creates 6 stego sets in `data\stego\`:
`lsb_0.1, lsb_0.2, lsb_0.4, lsbm_0.1, lsbm_0.2, lsbm_0.4`
(method = LSB replacement or LSB matching, number = payload in bits per pixel).

Only some sets: `python main.py make-stego --method lsb --payload 0.4`

---

## 5. Train and evaluate the models

### Option A – the full experiment (recommended for the dissertation) 📸
```powershell
python main.py experiment
```
This trains **SVM, Random Forest and CNN on all 6 datasets** (18 models), evaluates each
on the test set and writes:

| File | Content |
|---|---|
| `reports\results.md` / `results.csv` | Main results table (accuracy, precision, recall, F1, AUC, training time) |
| `reports\accuracy_vs_payload.png` | Accuracy against payload for each model |
| `reports\f1_comparison.png` | F1-score comparison |
| `reports\evaluations\*_confusion.png` | Confusion matrix per model |
| `reports\evaluations\*_roc.png` | ROC curve per model |

**Time estimate (GTX 1650):** feature extraction 10–20 min (first time only, then cached),
SVM/RF a few minutes each, CNN roughly 15–40 min per dataset → **about 2–5 hours in total**.
You can run it in parts:
```powershell
python main.py experiment --models svm rf          # fast part first
python main.py experiment --models cnn             # CNN later (e.g. overnight)
```
Models that already exist are skipped (use `--retrain` to train them again).
Results from separate runs are merged into one table (a newer result replaces an older one
for the same model/method/payload).

**Saving the training output to a file:** Python buffers output that is redirected, so run
`$env:PYTHONUNBUFFERED = "1"` first, then e.g.
`python main.py experiment --models cnn *> reports\run_cnn.txt` – the file then updates live.

*Measured on the development laptop (GTX 1650, 4,000 images):* BOSSbase download + `prepare`
+ `make-stego` ≈ 3 min of processing, SVM+RF experiment ≈ 12 min, CNN ≈ 30 s per epoch
(≈ 15 min per dataset at 30 epochs).

### Option B – one model at a time
```powershell
python main.py train --model rf  --method lsb --payload 0.4
python main.py train --model cnn --method lsbm --payload 0.4 --epochs 30
python main.py evaluate --model models\rf_lsb_0.4.joblib --method lsb --payload 0.4
```

### Train the general models used by `predict` and `scan` 📸
```powershell
python main.py train --model all --mixed
```
`--mixed` trains on all stego sets together, so the model recognises both methods and all
payloads. It creates `models\svm_mixed.joblib`, `models\rf_mixed.joblib`, `models\cnn_mixed.pt`.
`predict`/`scan` use `cnn_mixed.pt` by default.

Useful CNN options: `--epochs 40`, `--batch-pairs 8` (if the GPU runs out of memory),
`--amp` (mixed precision, faster on some GPUs), `--device cpu`.

---

## 6. Using the tool

### 6.1 Check one image 📸
Pick any file from a stego folder (and the file with the same name from `data\cover`):
```powershell
python main.py predict --image data\stego\lsb_0.4\1013.png
python main.py predict --image data\cover\1013.png
```
Example output:
```
File       : data\stego\lsb_0.4\1013.png
SHA-256    : 3f1c...e9
Size       : 256x256, 1 channel(s)
Model      : cnn_mixed.pt (CNN)
Result     : STEGO  (hidden data likely)
Confidence : 97.3%   (stego probability 0.9731)
```
Use another model with `--model models\rf_mixed.joblib`.

### 6.2 Scan a whole folder (forensic batch mode) 📸
```powershell
python main.py scan --folder C:\path\to\evidence --recursive
```
Prints one line per image and saves a CSV report in `reports\scan_<date>_<time>.csv` with:
file, SHA-256, result, confidence, stego probability, size, model, timestamp, notes.
Non-image files are ignored; corrupt images are listed as `ERROR` and the scan continues.

### 6.3 Hide and recover your own message (demo) 📸
```powershell
python main.py embed --image my_photo.png --output secret.png --message "Meet at 10" --key mypassword
python main.py extract --image secret.png --key mypassword
python main.py predict --image secret.png
```
- Output must be **PNG or BMP** (JPEG would destroy the hidden data).
- `--method lsbm` uses LSB matching instead of LSB replacement.
- A short message changes very few pixels, so it can be **too small to detect**. This is
  expected: detection depends on payload size (see the experiment results).

### 6.4 Compare a cover and a stego image visually (for poster / screencast)
```powershell
python demo\visualise.py data\cover\8159.png data\stego\lsb_0.4\8159.png demo\compare.png "LSB 0.4 bpp"
```
Prints the number of changed pixels, the +1/−1 balance and the PSNR, and saves a figure with
the original, the stego image, a map of changed pixels and both LSB planes.

### 6.5 Other commands
| Command | What it does |
|---|---|
| `python main.py --help` | List all commands |
| `python main.py <command> --help` | Options for one command |
| `python main.py info` | Environment, dataset and model status |
| `python main.py features` | Pre-compute the feature cache |
| `python main.py -v <command>` | Show detailed log messages |

All actions are logged in `reports\stegdetect.log`.

---

## 7. Troubleshooting

| Problem | Solution |
|---|---|
| `py` or `python` not found | Install Python 3.12 and tick "Add to PATH" |
| `No module named ...` | Activate the venv: `venv\Scripts\activate`, then `pip install -r requirements.txt` |
| `GPU (CUDA): not available` | Reinstall PyTorch with the CUDA command in section 2 |
| `CUDA out of memory` | Use `--batch-pairs 8` or `--batch-pairs 4` |
| `Cover images already exist` | Data was prepared before. Use `--force` to rebuild |
| `Stego set ... not found` | Run `python main.py make-stego` |
| `No trained model found` | Run `python main.py train --model cnn --mixed` |
| `Error: File is corrupt or not a valid image` | The file is damaged or not an image |
| Results around 50% accuracy | The model is guessing – check that the stego sets were created and train longer |
| One image gives a low / wrong confidence | Normal for very noisy/textured images (texture hides the ±1 changes). Judge the models by the test-set metrics, not by one image |
| Red `NativeCommandError` text in Windows PowerShell 5.1 | PowerShell wraps any error output in red; the line starting with `Error:` is the tool's real message |

---

## 8. How it works (short)

1. **Embedding** – stego images are made by changing the least significant bit of
   randomly chosen pixels (LSB replacement) or by adding ±1 (LSB matching).
2. **Features (SVM / RF)** – 701 numbers per image: SPAM Markov features of pixel
   differences, chi-square pairs-of-values statistics, a sample-pair estimate, noise-residual
   moments and LSB-plane statistics.
3. **CNN** – 20 fixed SRM high-pass filters remove image content and keep the noise where
   hidden data lives; five convolution blocks then learn to separate clean from stego.
4. **Decision** – each model outputs a stego probability; ≥ 0.5 means STEGO. Colour images
   are analysed channel by channel and the highest probability is reported.
