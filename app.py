import io
import json
import hashlib
import numpy as np
import streamlit as st
from PIL import Image, ImageOps

st.set_page_config(
    page_title="Medical Image Encryption & Decryption",
    page_icon="🔐",
    layout="wide"
)

# ------------------------------------------------------------
# Core algorithm based on the uploaded notebook:
# SHA-256 seed -> Logistic Map -> matrix scrambling -> XOR diffusion
# ------------------------------------------------------------

A = np.array([[1, 1], [1, 2]], dtype=np.int64)
A_INV = np.array([[2, -1], [-1, 1]], dtype=np.int64)
R = 3.999
MAX_SIDE = 2048


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def prepare_image(uploaded_file):
    """Read a JPEG and return a losslessly represented L or RGB pixel array."""
    image = Image.open(uploaded_file)
    image = ImageOps.exif_transpose(image)

    if image.mode in ("1", "L", "I", "I;16"):
        image = image.convert("L")
        mode = "L"
        array = np.asarray(image, dtype=np.uint8)
    else:
        image = image.convert("RGB")
        mode = "RGB"
        array = np.asarray(image, dtype=np.uint8)

    return array, mode


def logistic_key(x0: float, count: int, r: float = R) -> np.ndarray:
    """Generate uint8 key bytes from the Logistic Map."""
    if not (0.0 < x0 < 1.0):
        raise ValueError("Invalid Logistic Map initial value in key.")
    seq = np.empty(count, dtype=np.float64)
    x = x0
    for i in range(count):
        x = r * x * (1.0 - x)
        seq[i] = x
    return (seq * 256.0).astype(np.uint8)


def scramble(padded: np.ndarray) -> np.ndarray:
    """Apply the notebook's reversible matrix coordinate transformation."""
    n = padded.shape[0]
    out = np.zeros_like(padded)
    rows, cols = np.indices((n, n), dtype=np.int64)
    new_rows = (rows + cols) % n
    new_cols = (rows + 2 * cols) % n
    out[new_rows, new_cols] = padded
    return out


def inverse_scramble(scrambled: np.ndarray) -> np.ndarray:
    """Apply A^-1 modulo N to recover original pixel coordinates."""
    n = scrambled.shape[0]
    out = np.zeros_like(scrambled)
    rows, cols = np.indices((n, n), dtype=np.int64)
    original_rows = (2 * rows - cols) % n
    original_cols = (-rows + cols) % n
    out[original_rows, original_cols] = scrambled
    return out


def encrypt_array(array: np.ndarray, mode: str):
    height, width = array.shape[:2]
    side = max(height, width)

    if side > MAX_SIDE:
        raise ValueError(
            f"Image maximum dimension is {side}px. "
            f"For this demo app, please upload an image with maximum dimension "
            f"of {MAX_SIDE}px."
        )

    channels = 1 if mode == "L" else 3
    if channels == 1:
        padded = np.zeros((side, side), dtype=np.uint8)
        padded[:height, :width] = array
        source_bytes = array.tobytes()
    else:
        padded = np.zeros((side, side, 3), dtype=np.uint8)
        padded[:height, :width, :] = array
        source_bytes = array.tobytes()

    # Image-dependent SHA-256 seed, following the notebook.
    digest = sha256_bytes(source_bytes)
    seed_int = int(digest, 16)
    x0 = (seed_int % (10**12)) / (10**12)
    if x0 <= 0.0:
        x0 = 0.123456789123

    scrambled = scramble(padded)
    key_count = side * side * channels
    chaotic_key = logistic_key(x0, key_count, R)

    flat_scrambled = scrambled.reshape(-1)
    encrypted_flat = np.bitwise_xor(flat_scrambled, chaotic_key)
    encrypted = encrypted_flat.reshape(scrambled.shape)

    key_data = {
        "algorithm": "Notebook-based Logistic Map + Matrix Scrambling + XOR Diffusion",
        "version": 1,
        "original_width": int(width),
        "original_height": int(height),
        "padded_square_size": int(side),
        "image_mode": mode,
        "channels": int(channels),
        "logistic_x0": float(x0),
        "logistic_r": float(R),
        "plain_image_sha256": digest,
        "matrix_A": [[1, 1], [1, 2]],
        "matrix_A_inverse": [[2, -1], [-1, 1]],
        "encrypted_format": "PNG (lossless; do not convert to JPEG)"
    }
    return encrypted, key_data


def decrypt_array(encrypted: np.ndarray, key_data: dict):
    required = [
        "original_width", "original_height", "padded_square_size",
        "image_mode", "channels", "logistic_x0", "logistic_r",
        "plain_image_sha256"
    ]
    for item in required:
        if item not in key_data:
            raise ValueError(f"The key file is missing: {item}")

    side = int(key_data["padded_square_size"])
    width = int(key_data["original_width"])
    height = int(key_data["original_height"])
    mode = key_data["image_mode"]
    channels = int(key_data["channels"])

    if encrypted.shape[0] != side or encrypted.shape[1] != side:
        raise ValueError(
            "Encrypted image dimensions do not match the supplied key. "
            "Please use the matching encrypted PNG and key JSON."
        )
    if mode not in ("L", "RGB") or channels not in (1, 3):
        raise ValueError("Unsupported image mode in key file.")

    key_count = side * side * channels
    chaotic_key = logistic_key(
        float(key_data["logistic_x0"]),
        key_count,
        float(key_data["logistic_r"])
    )

    flat_encrypted = encrypted.reshape(-1)
    diffused_recovered = np.bitwise_xor(flat_encrypted, chaotic_key)
    scrambled = diffused_recovered.reshape(encrypted.shape)
    padded = inverse_scramble(scrambled)

    if mode == "L":
        recovered = padded[:height, :width]
    else:
        recovered = padded[:height, :width, :]

    recovered_hash = sha256_bytes(recovered.tobytes())
    expected_hash = key_data["plain_image_sha256"]

    if recovered_hash != expected_hash:
        raise ValueError(
            "Key verification failed. The image may be corrupted, "
            "the wrong key may have been uploaded, or the encrypted image "
            "may have been altered."
        )
    return recovered, mode


def image_to_png_bytes(array: np.ndarray, mode: str) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(array, mode=mode).save(buffer, format="PNG")
    return buffer.getvalue()


def key_to_json_bytes(key_data: dict) -> bytes:
    return json.dumps(key_data, indent=2).encode("utf-8")


st.title("🔐 Medical Image Encryption & Decryption")
st.caption(
    "JPEG input • Full-image scrambling and diffusion • "
    "Lossless encrypted PNG • Separate private key"
)

st.warning(
    "Research/demo implementation based on your notebook. "
    "The Logistic Map and XOR construction are not a substitute for "
    "standard authenticated encryption (such as AES-GCM) for protecting "
    "real patient data. Keep the key file private."
)

encrypt_tab, decrypt_tab = st.tabs(["🔒 1. Encryption", "🔓 2. Decryption"])

with encrypt_tab:
    st.subheader("Encrypt a JPEG image")
    st.write(
        "Upload a JPEG. The app processes the complete image, displays the "
        "encrypted result, and provides two separate downloads."
    )
    input_file = st.file_uploader(
        "Upload original JPEG image",
        type=["jpg", "jpeg"],
        key="encrypt_upload"
    )

    if input_file is not None:
        try:
            original_array, original_mode = prepare_image(input_file)
            st.write(
                f"Input dimensions: **{original_array.shape[1]} × "
                f"{original_array.shape[0]}** | Mode: **{original_mode}**"
            )
            with st.spinner("Encrypting the complete image..."):
                encrypted_array, key_data = encrypt_array(
                    original_array, original_mode
                )
                encrypted_png = image_to_png_bytes(
                    encrypted_array,
                    "L" if original_mode == "L" else "RGB"
                )
                key_json = key_to_json_bytes(key_data)

            col1, col2 = st.columns(2)
            with col1:
                st.markdown("**Original image**")
                st.image(original_array, use_container_width=True)
            with col2:
                st.markdown("**Encrypted image**")
                st.image(encrypted_array, use_container_width=True)

            st.success("Encryption completed for all image pixels.")
            st.download_button(
                "⬇️ Download encrypted image (PNG)",
                data=encrypted_png,
                file_name="encrypted_image.png",
                mime="image/png",
                use_container_width=True
            )
            st.download_button(
                "🔑 Download private key (JSON)",
                data=key_json,
                file_name="image_private_key.json",
                mime="application/json",
                use_container_width=True
            )
            st.info(
                "For decryption, upload BOTH downloaded files in the "
                "Decryption section. Do not edit or recompress the encrypted PNG."
            )
        except Exception as exc:
            st.error(f"Encryption failed: {exc}")

with decrypt_tab:
    st.subheader("Decrypt an encrypted image")
    st.write(
        "Upload the encrypted PNG and the matching JSON private key. "
        "The app verifies the recovered pixels using the original SHA-256 hash."
    )
    encrypted_file = st.file_uploader(
        "Upload encrypted image (PNG)",
        type=["png"],
        key="decrypt_image"
    )
    key_file = st.file_uploader(
        "Upload private key (JSON)",
        type=["json"],
        key="decrypt_key"
    )

    if encrypted_file is not None and key_file is not None:
        try:
            encrypted_pil = Image.open(encrypted_file)
            if encrypted_pil.mode not in ("L", "RGB"):
                encrypted_pil = encrypted_pil.convert("RGB")
            encrypted_array = np.asarray(encrypted_pil, dtype=np.uint8)
            key_data = json.load(key_file)

            with st.spinner("Decrypting and verifying the image..."):
                recovered_array, recovered_mode = decrypt_array(
                    encrypted_array, key_data
                )
                recovered_png = image_to_png_bytes(
                    recovered_array, recovered_mode
                )

            st.success(
                "Decryption successful! SHA-256 verification passed: "
                "the recovered pixel data exactly matches the input image "
                "as decoded by the app."
            )
            col1, col2 = st.columns(2)
            with col1:
                st.markdown("**Encrypted image**")
                st.image(encrypted_array, use_container_width=True)
            with col2:
                st.markdown("**Recovered original image**")
                st.image(recovered_array, use_container_width=True)

            st.download_button(
                "⬇️ Download recovered image (PNG)",
                data=recovered_png,
                file_name="recovered_original.png",
                mime="image/png",
                use_container_width=True
            )
        except Exception as exc:
            st.error(f"Decryption failed: {exc}")
    elif encrypted_file is not None or key_file is not None:
        st.info("Please upload both the encrypted PNG and its matching key JSON.")

st.divider()
st.caption(
    "Note: The original JPEG is decoded by Pillow before encryption. "
    "The recovered PNG preserves those decoded pixel values exactly; "
    "it is not a byte-for-byte copy of the original JPEG file."
)
