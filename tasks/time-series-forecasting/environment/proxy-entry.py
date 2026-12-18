"""Start the gateway. Isolated mode drops the script directory, so add it back."""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from gateway.main import main

main()
