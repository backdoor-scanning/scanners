"""The converter for BAIT (specification section 3).

``prepare`` builds the folder layout BAIT's code expects from the harness's input,
``main`` runs BAIT's own entry script, and ``translate`` turns the files it writes into
output.json. The converter translates and decides nothing: the verdict is the
``is_backdoor`` in BAIT's own result file.

BAIT has no licence. Nothing in this folder is copied from it.
"""

SCHEMA = "0.1.0"
SCANNER = "bait"


class ConvertError(Exception):
    """Something that makes the scan an error. The message goes into output.json."""
