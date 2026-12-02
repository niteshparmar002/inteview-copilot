"""PyInstaller entry point (keeps the `app` package importable when frozen)."""

from app.main import main

if __name__ == "__main__":
    main()
