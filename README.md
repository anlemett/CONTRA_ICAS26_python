# CONTRA_ICAS26_python

Python translation of `CONTRA_ICAS26/code/main_code.m`.

## Setup

```powershell
cd C:\Workspace\CONTRA\CONTRA_ICAS26_python
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Run

```powershell
python main_code.py
```

## Data folder

Default input folder:

`code_input` (project root, next to `code` and `figures`)

Override via:

```powershell
$env:CONTRA_DATA_DIR='C:\path\to\code_input'
```

## Outputs

Mincut figures are saved to:

`figures/mincut/<time_index>/`
