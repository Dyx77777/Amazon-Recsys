"""Print installed versions of all project dependencies to verify the .venv setup."""
import sys

print(f"python: {sys.version.split()[0]} ({sys.executable})")

modules = [
    "pandas",
    "numpy",
    "scipy",
    "sklearn",
    "surprise",
    "tqdm",
    "yaml",
    "matplotlib",
    "pytest",
]

for name in modules:
    try:
        mod = __import__(name)
        version = getattr(mod, "__version__", "unknown")
        print(f"{name}: {version}")
    except ImportError as e:
        print(f"{name}: IMPORT FAILED - {e}")
