"""0.4.2 (spec item 10; the owner's decision of 2026-12-16): how a count key is read.

A key is read with its spaces removed, its rightmost character being classical bit 0, over the circuit's classical
bits in order (qc.clbits), across every register. This is how `join_data().get_counts()` writes keys ("1001" for
a[0] = 1, a[1] = 0, b[0] = 0, b[1] = 1) and how the older spaced form ("10 01", the last register first) reads once
its spaces are removed. psf-os's readers already read keys this way (key.replace(" ", "")[-1 - i]); this module names
the rule so that new readers use one helper. The other reading (the spaced words taken left to right as the registers
in order) gives one register's bits to another and is not used.
"""


def clean(key):
    """The key with its spaces removed."""
    return key.replace(" ", "")


def bit(key, i):
    """Classical bit i (an index into qc.clbits) of a count key, as an int."""
    return int(clean(key)[-1 - i])


def bits(key):
    """All classical bits of a key, bit 0 first."""
    k = clean(key)
    return [int(c) for c in reversed(k)]
