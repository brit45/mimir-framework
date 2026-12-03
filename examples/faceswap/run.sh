#!/usr/bin/env bash
set -euo pipefail

faceswap_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# Éviter de mélanger les extensions compilées de plusieurs versions de Python.
unset PYTHONPATH PYTHONHOME
faceswap_python="$faceswap_dir/.venv/bin/python"
if [[ ! -x "$faceswap_python" ]]; then
    if [[ -x /usr/bin/python3 ]]; then
        /usr/bin/python3 -m venv "$faceswap_dir/.venv"
    else
        python3 -m venv "$faceswap_dir/.venv"
    fi
fi
if ! "$faceswap_python" -c 'import numpy, cv2; assert int(cv2.__version__.split(".")[0]) == 4; assert hasattr(cv2, "FaceDetectorYN")' >/dev/null 2>&1; then
    echo "Installation de NumPy et OpenCV 4 dans examples/faceswap/.venv…"
    "$faceswap_python" -m pip install -r "$faceswap_dir/requirements.txt"
fi
exec "$faceswap_python" "$faceswap_dir/auto_faceswap.py" "$@"
