# -*- coding: utf-8 -*-
"""Enable ``python -m unitport`` (mirrors the ``unitport`` console script)."""

import sys

from .cli import main

if __name__ == "__main__":
    sys.exit(main())
