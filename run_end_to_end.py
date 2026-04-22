from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from baseline_nlp.pipeline import run_end_to_end_with_console_story


if __name__ == "__main__":
    run_end_to_end_with_console_story()
