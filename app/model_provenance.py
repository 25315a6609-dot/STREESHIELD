import hashlib
import os
import platform
import sys

import numpy as np
import tensorflow as tf


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def model_runtime_metadata(model_path):
    if not os.path.isfile(model_path):
        return {
            "artifact": model_path,
            "available": False,
            "sha256": None,
        }
    return {
        "artifact": os.path.basename(model_path),
        "available": True,
        "sha256": sha256_file(model_path),
        "tensorflow_version": tf.__version__,
        "numpy_version": np.__version__,
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
    }
