"""
Utilitas autentikasi SIGAP-OWTL menggunakan PBKDF2-HMAC-SHA256.
Tidak memerlukan dependensi eksternal di luar pustaka standar Python.
"""

import hashlib
import hmac
import os

_ALGO = "pbkdf2_sha256"
_ITERATIONS = 200_000


def hash_password(password: str) -> str:
    """Menghasilkan hash kata sandi dengan salt acak 16-byte."""
    if not password:
        raise ValueError("Password tidak boleh kosong.")
    salt = os.urandom(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, _ITERATIONS)
    return f"{_ALGO}${_ITERATIONS}${salt.hex()}${dk.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    """Memverifikasi kata sandi terhadap hash tersimpan secara constant-time."""
    if not password or not stored_hash:
        return False
    try:
        algo, iter_str, salt_hex, dk_hex = stored_hash.split("$", 3)
        if algo != _ALGO:
            return False
        iterations = int(iter_str)
        salt = bytes.fromhex(salt_hex)
        expected_dk = bytes.fromhex(dk_hex)
    except (ValueError, TypeError):
        return False

    actual_dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations)
    return hmac.compare_digest(actual_dk, expected_dk)
