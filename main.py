"""Local convenience wrapper delegating to `small_mrz.cli:main`."""

from small_mrz.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
