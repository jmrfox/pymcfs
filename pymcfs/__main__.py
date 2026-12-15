"""Allow ``python -m pymcfs`` as an alias for the ``pymcfs`` command."""
from .cli import main

raise SystemExit(main())
