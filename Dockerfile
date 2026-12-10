# Replication image for "Calibration and Uncertainty Characterization for
# Ultra-Wideband Two-Way-Ranging Measurements" (Shalaby et al., ICRA 2023),
# package `pyuwbcalib` (https://github.com/decargroup/uwb_calibration).
#
# CPU only, no ROS install needed (rosbags are read with bagpy).
#
# Build:
#   docker build --progress=plain -t osrr/decargroup__uwb_calibration:demo .
#
# Data: the paper's own 2022 calibration bags are not public. The demo uses the
# authors' later public MILUV dataset (figshare+ 10.25452/figshare.plus.28386041),
# archive uwb_calib.zip, sessions bias_calibration_tags0/1 (3 quadcopters x 2 tags,
# same hardware/moment arms as the paper). Fetch only the needed members (~7 GB
# compressed, ~7.4 GB of bags) with:
#   docker run --rm -v /path/to/data:/data osrr/decargroup__uwb_calibration:demo \
#       python3 /opt/demo/fetch_miluv_uwb_calib.py /data bias_calibration_tags0
#
# Run (default command = calibration demo on every session found under /data/uwb_calib):
#   docker run --rm --name osrr_uwbcalib -v /path/to/data:/data \
#       osrr/decargroup__uwb_calibration:demo
# Prints per-session bias mean/std/median before and after antenna-delay and
# power-correlated calibration, compares with the authors' released
# uwb_calib_results.pickle, and ends with "[demo] RESULT: PASS|FAIL".
FROM python:3.10-slim-bookworm

ENV DEBIAN_FRONTEND=noninteractive PIP_NO_CACHE_DIR=1 MPLBACKEND=Agg PYTHONUNBUFFERED=1 MPLCONFIGDIR=/tmp/mpl HOME=/tmp
RUN apt-get update && apt-get install -y --no-install-recommends git build-essential && rm -rf /var/lib/apt/lists/*

# Versions of the repo's era (last commit 2024-03); pandas<2.2 keeps fillna(method=...) working.
RUN pip install "numpy==1.26.4" "pandas==2.1.4" "scipy==1.11.4" "matplotlib==3.8.4" \
        "seaborn==0.13.2" "bagpy==0.5" "remotezip==0.12.3" "requests"
# pymlg builds a pybind11 C++ extension (needs a compiler)
RUN pip install "pymlg @ git+https://github.com/decargroup/pymlg@main"

COPY setup.py README.md /opt/uwb_calibration/
COPY pyuwbcalib /opt/uwb_calibration/pyuwbcalib
RUN pip install --no-deps /opt/uwb_calibration && python -c "import pyuwbcalib, bagpy, pymlg; print('imports ok')"
COPY docker/ /opt/demo/
ENV MPLCONFIGDIR=/tmp

WORKDIR /data
CMD ["python3", "/opt/demo/run_demo.py", "/data"]
