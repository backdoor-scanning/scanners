"""The converter for The Trigger in the Haystack (specification section 3).

``prepare`` turns the harness's input into the scanner's own config, ``main`` runs the
scanner's three scripts, and ``translate`` turns the files they write into output.json.
The converter translates and decides nothing: the verdict is the one in the scanner's
own verdict file.
"""

SCHEMA = "0.1.0"
SCANNER = "haystack"


class ConvertError(Exception):
    """Something that makes the scan an error. The message goes into output.json."""
