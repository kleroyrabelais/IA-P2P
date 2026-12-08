# CI locale équivalente au workflow GitHub Actions (T-204, CDC §17.4)

Même séquence que `.github/workflows/tests.yml` : installation éditable puis tests.

```powershell
py -m pip install -e .[dev]
py -m pytest -q
```

Sous Linux/macOS, remplacer `py` par `python3`.