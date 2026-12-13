"""Seal bounded backup payloads with independent recipient and signer keys."""
from __future__ import annotations

from hashlib import sha256
from pathlib import Path
from stat import S_IMODE, S_ISREG

from cryptography.exceptions import InvalidSignature, InvalidTag
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey, X25519PublicKey
from cryptography.hazmat.primitives.hpke import AEAD, KDF, KEM, Suite
from cryptography.hazmat.primitives.serialization import load_pem_private_key, load_pem_public_key

__all__ = ['MAX_STATE_BYTES', 'MAX_SEALED_BYTES', 'seal_state', 'open_state',
           'sealing_keys', 'recovery_keys', 'verification_keys', 'verify_seal']

MAX_STATE_BYTES = 64 * 1024 * 1024
_MAGIC = b'learndl-state\x00\x01'
_KEY_ID_LENGTH = 32
_HEADER_LENGTH = len(_MAGIC) + 3 * _KEY_ID_LENGTH
_SIGNATURE_LENGTH = 64
MAX_SEALED_BYTES = MAX_STATE_BYTES + _HEADER_LENGTH + 32 + 16 + _SIGNATURE_LENGTH
_SUITE = Suite(KEM.X25519, KDF.HKDF_SHA256, AEAD.AES_256_GCM)


def _id(key: Ed25519PublicKey | X25519PublicKey) -> bytes:
    return sha256(key.public_bytes_raw()).digest()


def _key_bytes(path: Path, *, private: bool) -> bytes:
    if any(item.is_symlink() for item in (path, *path.parents)):
        raise ValueError('State key path contains a symbolic link')
    mode = path.stat(follow_symlinks=False).st_mode
    if not S_ISREG(mode) or private and S_IMODE(mode) & 0o077:
        raise ValueError('State key must be an ordinary file with private permissions')
    with path.open('rb') as stream:
        key = stream.read(8193)
    if not 0 < len(key) <= 8192:
        raise ValueError('Invalid state key file size')
    return key


def sealing_keys(recipient_path: Path, signer_path: Path) -> tuple[X25519PublicKey, Ed25519PrivateKey]:
    recipient = load_pem_public_key(_key_bytes(recipient_path, private=False))
    signer = load_pem_private_key(_key_bytes(signer_path, private=True), password=None)
    if not isinstance(recipient, X25519PublicKey) or not isinstance(signer, Ed25519PrivateKey):
        raise ValueError('State sealing requires X25519 recovery public and Ed25519 signing private keys')
    return recipient, signer


def verification_keys(recipient_path: Path, signer_path: Path) -> tuple[X25519PublicKey, Ed25519PublicKey]:
    recipient = load_pem_public_key(_key_bytes(recipient_path, private=False))
    signer = load_pem_public_key(_key_bytes(signer_path, private=False))
    if not isinstance(recipient, X25519PublicKey) or not isinstance(signer, Ed25519PublicKey):
        raise ValueError('State upload requires X25519 recovery and Ed25519 signing public keys')
    return recipient, signer


def recovery_keys(recipient_path: Path, signer_path: Path) -> tuple[X25519PrivateKey, Ed25519PublicKey]:
    recipient = load_pem_private_key(_key_bytes(recipient_path, private=True), password=None)
    signer = load_pem_public_key(_key_bytes(signer_path, private=False))
    if not isinstance(recipient, X25519PrivateKey) or not isinstance(signer, Ed25519PublicKey):
        raise ValueError('State recovery requires X25519 recovery private and Ed25519 signing public keys')
    return recipient, signer


def seal_state(payload: bytes, recipient: X25519PublicKey, signer: Ed25519PrivateKey, *, binding: bytes) -> bytes:
    """Encrypt for the offline recovery key and sign the resulting envelope."""
    if not 0 < len(payload) <= MAX_STATE_BYTES:
        raise ValueError('State bundle exceeds its plaintext budget')
    header = _MAGIC + _id(recipient) + _id(signer.public_key()) + sha256(binding).digest()
    encrypted = header + _SUITE.encrypt(payload, recipient, info=header)
    return encrypted + signer.sign(encrypted)


def verify_seal(blob: bytes, recipient: X25519PublicKey, signer: Ed25519PublicKey, *, binding: bytes) -> None:
    """Verify origin and associated backup identity without a private recovery key."""
    if not _HEADER_LENGTH + _SIGNATURE_LENGTH < len(blob) <= MAX_SEALED_BYTES:
        raise ValueError('Invalid state bundle size')
    header = _MAGIC + _id(recipient) + _id(signer) + sha256(binding).digest()
    if not blob.startswith(header):
        raise ValueError('State bundle key or format does not match')
    try:
        signer.verify(blob[-_SIGNATURE_LENGTH:], blob[:-_SIGNATURE_LENGTH])
    except InvalidSignature:
        raise ValueError('State bundle authentication failed') from None


def open_state(blob: bytes, recipient: X25519PrivateKey, signer: Ed25519PublicKey, *, binding: bytes) -> bytes:
    """Verify origin and associated backup identity before decrypting."""
    verify_seal(blob, recipient.public_key(), signer, binding=binding)
    header = blob[:_HEADER_LENGTH]
    try:
        return _SUITE.decrypt(blob[_HEADER_LENGTH:-_SIGNATURE_LENGTH], recipient, info=header)
    except (InvalidTag, ValueError):
        raise ValueError('State bundle authentication failed') from None
