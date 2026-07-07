"""Allow ``python -m tensorspectra`` execution."""

from tensorspectra.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
