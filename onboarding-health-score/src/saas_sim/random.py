"""Counter-based Philox4x32-10 (Random123); independent of row order and batching.

Counter words are organization, day, rollout and namespace block. A BLAKE2b
digest of (seed, world, namespace) supplies the 64-bit Philox key. The daily
kernel uses consecutive four-word blocks. The published zero-vector test
covers the round constants, word order and key schedule.
"""

from functools import lru_cache
from hashlib import blake2b

import numpy as np

_MASK = np.uint64(0xFFFFFFFF)


@lru_cache(maxsize=512)
def _key(seed, world, name):
    digest = blake2b(f"{seed}|{world}|{name}".encode(), digest_size=8).digest()
    a, b = np.frombuffer(digest, dtype="<u4")
    return int(a), int(b)


def philox(counter, key):
    a, b, c, d = counter
    key_lo, key_hi = key
    for _ in range(10):
        p = np.uint64(0xD2511F53) * a.astype("uint64")
        q = np.uint64(0xCD9E8D57) * c.astype("uint64")
        a, b, c, d = (
            (q >> 32).astype("uint32") ^ b ^ key_lo,
            q.astype("uint32"),
            (p >> 32).astype("uint32") ^ d ^ key_hi,
            p.astype("uint32"),
        )
        key_lo = (key_lo + 0x9E3779B9) & 0xFFFFFFFF
        key_hi = (key_hi + 0xBB67AE85) & 0xFFFFFFFF
    return a, b, c, d


def _word(values):
    values = np.asarray(values)
    if values.size and (values.dtype.kind not in "iu" or values.min() < 0 or values.max() > _MASK):
        raise ValueError("Philox coordinates must be unsigned 32-bit integers")
    return values.astype("uint32", copy=False)


def keyed_uniform(seed, world, org_ids, day, draw_id, rollout=0):
    org, t, r = np.broadcast_arrays(_word(org_ids), _word(day), _word(rollout))
    words = philox((org, t, r, np.zeros_like(org)), _key(seed, world, draw_id))
    return words[0].astype("float64") * (2.0**-32)


def draw_matrix(config, ids, day, rollout, namespace, width):
    # Packed round evaluation amortizes Python overhead over every draw and org.
    org, t, r = np.broadcast_arrays(_word(ids), _word(day), _word(rollout))
    blocks = np.arange((width + 3) // 4, dtype="uint32")[:, None]
    words = philox(
        (org[None, :], t[None, :], r[None, :], blocks), _key(config.seed, config.world, namespace)
    )
    return np.stack(words, axis=1).reshape(-1, len(org))[:width].astype("float64") * (2.0**-32)
