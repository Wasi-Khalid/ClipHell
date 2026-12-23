"""Packaged entry point for ClipHell desktop builds."""
import multiprocessing

from cliphell.desktop import main

if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
