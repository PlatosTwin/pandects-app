"""`python -m etl.agent` entry point."""

import sys

from etl.agent.cli import main

if __name__ == "__main__":
    sys.exit(main())
