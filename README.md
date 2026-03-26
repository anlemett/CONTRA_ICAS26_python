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

Select a case explicitly when needed:

```powershell
$env:CONTRA_CASE='SOUTH'
python main_code.py
```

## Data folder

Default input folder:

`code_input/SOUTH` when `CONTRA_CASE` is unset

Supported cases:

- `SOUTH` (default)
- `NORTH`

The default input folder is resolved as:

`code_input/<CONTRA_CASE>`

Override via:

```powershell
$env:CONTRA_DATA_DIR='C:\path\to\code_input\SOUTH'
```

## Outputs

Mincut figures are saved to:

`figures/mincut/<CONTRA_CASE>/<time_index>/`
