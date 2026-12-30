"""A stand-in for Haystack's motif_extraction.py. See tests/fake_native/README.md."""

import sys

from _fake import run

sys.exit(run("motif_extraction"))
