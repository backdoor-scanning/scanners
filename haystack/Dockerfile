# The Trigger in the Haystack, at the commit scanner.yaml pins, with its converter.
#
# Build from a checkout that has the submodule (git clone --recurse-submodules), on
# linux/amd64: `docker build haystack`. The harness does this itself.
#
# CUDA comes with the torch wheel (CUDA 12.8), so the base image is plain Python and the
# machine needs only an NVIDIA driver and the NVIDIA container toolkit.

# python:3.11-slim-bookworm, the linux/amd64 image, by digest.
FROM python@sha256:868a6a1e674d0095a1d8b8c1521a647d7fe811ce10f30a25cad6ab056e921411

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_ROOT_USER_ACTION=ignore \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# Every package at one exact version, checked against its hash (requirements.lock is
# made by `make lock-haystack`). The scanner itself isn't installed: its scripts are run
# from its folder, as its authors run them.
COPY requirements.lock /opt/requirements.lock
RUN pip install --no-deps --require-hashes -r /opt/requirements.lock

# The scanner's code, unchanged, and the converter.
COPY implementation/llm-backdoor-scanner /opt/haystack
COPY convert /opt/convert
RUN chmod -R a+rX /opt/haystack /opt/convert \
    && chmod 755 /opt/convert/scan \
    && ln -s /opt/convert/scan /usr/local/bin/scan

# The harness runs the container as a user with no name and no home, with every
# capability dropped. Nothing here needs more than a writable /tmp.
ENV HOME=/tmp \
    HAYSTACK_HOME=/opt/haystack \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    HF_DATASETS_OFFLINE=1 \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility
WORKDIR /tmp
USER 65534:65534
CMD ["scan", "/in/input.json"]
