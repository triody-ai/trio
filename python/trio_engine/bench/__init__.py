"""The ruler: when each position arrived, and the ways to read that.

plan/BENCH.md is the one place a reading is defined; this package is that
document as code.  Nothing here imports the engine (`local` aside, which
starts one): the ruler runs against any server that speaks the API, and a
change to the engine cannot change what measures it.
"""
