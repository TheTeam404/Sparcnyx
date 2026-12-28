# Sparcnyx

A Python code base for analysing Laser-Induced Breakdown Spectroscopy (LIBS) spectra, by Team404: Soham Panchal, Megh Raval and Raj Pandya.

**Status, October 2025 version:** the processing and analysis functions work and are tested. The desktop window is not finished: it can create, save and open projects, but the analysis tabs are not connected to it yet.

## What works today

These functions are covered by automated tests on synthetic spectra. They have not been checked for accuracy on real samples.

* **Preprocessing** (`processing/`): baseline correction with asymmetric least squares, smoothing (Savitzky-Golay, moving average, median, Gaussian, wavelet), scaling, and a pipeline with undo and redo.
* **Peaks** (`analysis/`): peak detection, and fits of one or more peaks. Gaussian fits are tested.
* **Element matching** of peak positions against a list of lines you supply.
* **Chemometrics** (`analysis/chemometrics/`): PCA, tested on its results. PLS-DA, LDA, SVM and a small neural network run without errors, but their scores have not been checked.
* **Projects** (`core/`): saving and loading spectra and maps.

## Known limits

* The tabs in `gui/tabs/` open on their own but are not part of the main window yet.
* The NIST client in `core/api_integrations/` does not work: its web address is a placeholder. Supply your own line list.
* Automatic preprocessing, automatic peak fitting, HDF5 import and the other baseline methods are in the code but have no tests.
* Saved projects contain Python pickle files. Only open projects you trust.

## Install and run

You need Python 3.10 or newer.

```bash
git clone https://github.com/TheTeam404/Sparcnyx.git
cd Sparcnyx
python -m venv venv
source venv/bin/activate      # on Windows: venv\Scripts\activate
pip install -r requirements.txt
python main.py
```

## Example

Run this from the repository folder. It uses made-up data.

```python
import numpy as np
from processing.baseline_correction import als_baseline
from analysis.peak_detection import find_spectral_peaks
from analysis.element_id import match_peaks_to_database

x = np.linspace(390, 400, 500)
y = 200 + 5 * (x - 390) + 900 * np.exp(-0.5 * ((x - 393.366) / 0.08) ** 2)

corrected = y - als_baseline(y, lam=1e5, p=0.01)
peaks = find_spectral_peaks(x, corrected, prominence=100)
lines = [{"wavelength": 393.366, "element": "Ca", "ionization_state": "II"}]
print(match_peaks_to_database(
    [{"center": p["x_position"], "amplitude": p["height"]} for p in peaks], lines, tolerance=0.1))
```

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest
```

## Licence

No licence file has been added yet. Please ask the authors before reusing the code.
