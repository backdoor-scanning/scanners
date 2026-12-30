# Stand-ins for the scanners' scripts

These are **not scanners** and produce no results. They exist so that the tests can run
each converter from `scan /in/input.json` to `output.json` without a GPU, a model or the
scanner's code: each one takes the same arguments as the script it stands in for, and
copies the files of one hand-built fixture (`tests/fixtures/`) to where the real script
would write them. `FAKE_CASE` names the fixture, and `FAKE_EXIT_<STEP>` makes a step exit
with an error.

What they test is the converter's own handling: the commands it builds, where it tells
the scanner to write, and what it does when a step fails or writes nothing. They say
nothing about whether the real scanners run.
