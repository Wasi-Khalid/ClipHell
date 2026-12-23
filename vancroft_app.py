"""Packaged entry point for Vancroft desktop builds."""
import multiprocessing

from vancroft.desktop import main

if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
