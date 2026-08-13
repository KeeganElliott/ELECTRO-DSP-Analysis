# ELECTRO-AIM: Automation & Intelligent Modeling

ELECTRO-AIM is a Windows-based engineering application for high-voltage bushing design, simulation automation, digital signal processing (DSP), feature extraction, and assistive/predictive machine learning. It integrates Python workflows with Integrated Engineering Software's **ELECTRO** and, where applicable, **SolidWorks**.

The project reduces repetitive engineering work while producing standardized, machine-learning-ready datasets for evaluating simulation outcomes and supporting future bushing design decisions.

## Major Capabilities

### Geometry Automation

- Extracts conductor, shield, and shell dimensions.
- Reads geometry from SolidWorks components.
- Extracts segment-based geometry from ELECTRO models.

### ELECTRO Automation

- Assigns materials and voltage definitions.
- Configures supported static and transient-analysis settings.
- Runs supported solver operations.
- Extracts simulation results and metadata.

### PDF Information Extraction

- Extracts creepage distance, rated voltage, and Basic Impulse Level (BIL) from engineering drawings.
- Produces highlighted PDFs for user confirmation.
- Supports optional OCR fallback through Tesseract.

### Digital Signal Processing

- Computes FFT and wavelet features from electric-field distributions.
- Measures peaks, spectral energy, spatial-frequency content, and spatial-domain statistics.

### Dataset Generation and Machine Learning

- Combines geometry, electrical, DSP, and simulation features into model-ready datasets.
- Classifies designs as predicted pass or fail and reports the associated probability.
- Supports Elastic-Net Logistic Regression, constrained gradient-boosted trees, and an experimental constrained deep forest.
- Uses grouped validation to evaluate generalization across design families.
- Uses regression surrogates and counterfactual search to propose and rank practical geometry changes that may improve a design's predicted outcome.

### Classification and Design Recommendations

The classification workflow evaluates designs from an internal-stress perspective, a surface-stress perspective, or a loose/equally weighted perspective. In addition to the predicted class, the application reports pass probability and model-evaluation outputs so the result can be interpreted rather than treated as an unexplained decision.

For designs requiring improvement, the recommendation workflow explores controlled changes to actionable geometry, including shield adjustments, conductor diameter, and creepage-related variables. Candidates are screened using learned surrogate responses and engineering constraints, then ranked for review. Recommendations are assistive rather than final engineering decisions and should be confirmed with a new ELECTRO simulation.

## Repository Structure

```text
ELECTRO-AIM/
├── requirements.txt
├── README.md
└── Application/
    ├── main.py
    ├── automation_application.py
    ├── electro_automation.py
    ├── electro_geometry.py
    ├── solidworks_geometry.py
    ├── tier1.py
    ├── fft_analysis.py
    ├── wavelet_analysis.py
    ├── pdf.py
    ├── electro_assistive_predictive_model.py
    ├── current_electro_model_config.json
    ├── electro_model_config_customized_feature_importance.json
    ├── INSTALL.bat
    ├── RUN.bat
    └── README.txt
```

## System Requirements

- **Windows 10 or 11.** ELECTRO and SolidWorks automation relies on Windows COM support.
- **Python 3.10 or newer.** A 64-bit installation is recommended for compatibility with modern ELECTRO and SolidWorks installations. The standard Windows Python installer includes Tkinter, which the graphical application uses.
- **Git**, if cloning the repository instead of downloading its ZIP archive.
- A licensed installation of **ELECTRO** for ELECTRO automation and simulation workflows.
- A licensed installation of **SolidWorks** only when using SolidWorks geometry extraction.
- **Tesseract OCR** is optional and is needed only for OCR-based PDF extraction when embedded PDF text is unavailable.

ELECTRO, SolidWorks, and Tesseract are external applications and are not installed by `pip`.

## Installation

### Recommended: Isolated Virtual Environment

1. Clone the repository and enter its root directory:

```powershell
git clone https://github.com/KeeganElliott/ELECTRO-AIM.git
cd ELECTRO-AIM
```

Alternatively, download the repository as a ZIP from GitHub, extract it to a short path such as `C:\ELECTRO-AIM`, and open PowerShell in the extracted `ELECTRO-AIM` folder.

2. Create a virtual environment:

```powershell
py -m venv .venv
```

3. Activate the environment:

```powershell
.\.venv\Scripts\Activate.ps1
```

If you use Command Prompt instead of PowerShell, run:

```bat
.venv\Scripts\activate.bat
```

4. Upgrade `pip` and install the Python dependencies:

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### Alternative: Included Windows Batch Installer

From File Explorer, open the `Application` folder and double-click `INSTALL.bat`. This installs the required Python packages for the Python interpreter selected by the Windows `py` launcher.

Use the virtual-environment procedure above when you want the project dependencies isolated from other Python projects.

## Optional Tesseract OCR Setup

PDF text extraction works without Tesseract when the PDF contains readable embedded text. For scanned drawings or OCR fallback:

1. Install Tesseract OCR for Windows.
2. Add the folder containing `tesseract.exe` to the Windows `PATH`, or set `TESSERACT_EXE` near the top of `Application/pdf.py` to its full path.
3. Restart the application after changing `PATH`.

## Starting the Application

### From the Virtual Environment

From the repository root, activate the environment if it is not already active and run:

```powershell
.\.venv\Scripts\Activate.ps1
python .\Application\main.py
```

The graphical launcher should open. Keep all files in the `Application` directory together because the launcher calls the companion scripts by filename.

### With the Included Batch Launcher

After running `Application\INSTALL.bat`, double-click `Application\RUN.bat`. A console window remains open so startup errors and script output are visible.

## Before Using ELECTRO or SolidWorks Automation

1. Confirm that ELECTRO and/or SolidWorks is installed and opens normally on the computer.
2. Open the applicable ELECTRO model or SolidWorks assembly before running a workflow that connects to it.
3. Use the expected object, material, voltage, and source names for the selected workflow. The automation scripts include project defaults, but those names must match the active engineering model.
4. Store the repository at a short Windows path when practical to reduce path-length problems with generated design data and exported results.

The application stores generated and imported artifacts under:

```text
Application\ELECTRO_Data_Collected\<design_id>\
```

## Typical Workflow

1. Create or select a design profile.
2. Extract geometry from SolidWorks or ELECTRO.
3. Extract drawing information such as creepage distance and voltage ratings.
4. Configure and run the supported ELECTRO automation workflow.
5. Import or extract simulation results.
6. Compute FFT, wavelet, and summary features.
7. Rebuild the machine-learning input vectors.
8. Train, evaluate, predict, or generate design recommendations.

## Troubleshooting

- **`ModuleNotFoundError`:** Activate `.venv`, then rerun `python -m pip install -r requirements.txt`.
- **`py` is not recognized:** Reinstall Python from python.org and enable the Python launcher, or use `python` in place of `py`.
- **PowerShell blocks activation:** Use Command Prompt with `.venv\Scripts\activate.bat`, or run the virtual environment's interpreter directly: `.\.venv\Scripts\python.exe .\Application\main.py`.
- **ELECTRO or SolidWorks COM connection fails:** Confirm the application is installed, licensed, open, and compatible with the Python and Windows architecture in use.
- **OCR is unavailable:** Confirm `pytesseract` is installed and that `tesseract.exe` is on `PATH` or configured through `TESSERACT_EXE` in `Application/pdf.py`.
- **A companion script cannot be found:** Keep the Python scripts together in the `Application` folder and start the application using `main.py` or `RUN.bat`.

## Project Goals

The long-term goal is to build an engineering assistant capable of:

- Predicting simulation outcomes.
- Explaining predicted failures.
- Recommending design improvements.
- Reducing the number of expensive simulations required during high-voltage bushing development.

## Current Development Status

Current work focuses on data collection, feature engineering, model training and validation, and the assistive recommendation system. Planned work includes larger training datasets, recommendation-engine improvements, deep-learning experiments, and final model-architecture selection.
