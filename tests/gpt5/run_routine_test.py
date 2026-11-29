"""Run a GPT5 research test with local results and protocol archiving."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tests.glm5.run_routine_test import main


if __name__ == '__main__':
    raise SystemExit(main(suite='gpt5'))
