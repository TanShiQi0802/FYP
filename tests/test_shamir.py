import random

from _harness import raises
from vanguard_fl.crypto.field import P
from vanguard_fl.crypto.shamir import LagrangeCache, reconstruct, share


def test_any_threshold_subset_recovers():
    rng = random.Random(0)
    secret = rng.randrange(P)
    holders = list(range(10))
    shares = share(secret, 4, holders)
    for _ in range(20):
        subset = rng.sample(holders, 4)
        assert reconstruct({h: shares[h] for h in subset}) == secret


def test_extra_shares_are_harmless():
    secret = 12345678901234567890
    shares = share(secret, 3, list(range(8)))
    assert reconstruct(shares) == secret


def test_below_threshold_reveals_nothing():
    secret = 42
    shares = share(secret, 5, list(range(9)))
    for k in range(1, 5):
        guess = reconstruct({h: shares[h] for h in range(k)})
        assert guess != secret


def test_rejects_impossible_threshold():
    with raises(ValueError):
        share(1, 5, [0, 1, 2])


def test_cache_matches_uncached_and_actually_caches():
    cache = LagrangeCache()
    secret = 987654321
    holders = list(range(6))
    shares = share(secret, 3, holders)
    subset = {h: shares[h] for h in (1, 3, 5)}
    assert cache.reconstruct(subset) == secret
    hits_before = cache.hits
    assert cache.reconstruct(subset) == secret
    assert cache.hits == hits_before + 1
