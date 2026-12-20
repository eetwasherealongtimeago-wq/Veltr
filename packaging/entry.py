"""Entry point of the packaged app (PyInstaller builds Veltr.exe / Veltr.app and veltr-cli from this)."""
import multiprocessing
import sys

if __name__ == "__main__":
    multiprocessing.freeze_support()
    from veltr.__main__ import main
    sys.exit(main())
