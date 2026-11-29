# Contributing

## Development setup

### Windows

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pytest
```

### Linux

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pytest
```

## Changes

- Keep changes small and focused.
- Add or update tests for behavior changes.
- Run `python -m pytest` before submitting a pull request.
- Do not commit `.env`, virtual environments, generated Chroma data, model
  downloads, or uploaded PDFs.
- Be precise in pull request descriptions: include the user-visible behavior,
  test commands, and any known limitations.
