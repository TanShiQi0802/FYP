import random

from _harness import raises
from vanguard_fl.crypto.field import P, bytes_to_field, field_to_bytes, inv


def _miller_rabin(n: int, rounds: int = 64) -> bool:
    if n < 2:
        return False
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n % p == 0:
            return n == p
    d, r = n - 1, 0
    while d % 2 == 0:
        d //= 2
        r += 1
    rng = random.Random(1234)
    for _ in range(rounds):
        a = rng.randrange(2, n - 1)
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(r - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def test_modulus_is_prime():
    assert P == 2**256 - 189
    assert _miller_rabin(P)


def test_modulus_is_largest_prime_below_2_256():
    assert all(not _miller_rabin(2**256 - k) for k in range(1, 189))


def test_inverse():
    rng = random.Random(7)
    for _ in range(50):
        a = rng.randrange(1, P)
        assert a * inv(a) % P == 1


def test_byte_roundtrip():
    b = b"\x01" * 32
    assert field_to_bytes(bytes_to_field(b)) == b


def test_rejects_values_that_would_wrap():
    with raises(ValueError):
        bytes_to_field(b"\xff" * 32)
