# BAIT, at the commit scanner.yaml pins, with its converter.
#
# BAIT HAS NO LICENCE. This image holds its code, so it is built on the machine that runs
# the scan and stays there: never push it to a registry, and never share it. The code
# comes from the submodule in the build context and from nowhere else.
#
# Build from a checkout that has the submodule (git clone --recurse-submodules), on
# linux/amd64: `docker build bait`. The harness does this itself.
#
# CUDA comes with the torch wheel that BAIT's requirements pin (torch 2.0.1, CUDA 11.7),
# so the base image is plain Python and the machine needs only an NVIDIA driver and the
# NVIDIA container toolkit. CUDA 11.7 has no support for GPUs newer than the RTX 30 and
# A100 generation.

# python:3.10-slim-bookworm, the linux/amd64 image, by digest. BAIT's README asks for 3.10.
FROM python@sha256:db6ee5170ebce0f4d165af242e8e77addc08bd9ffc37e8b1815752cf027aa4f8

LABEL org.backdoor-scanning.publish="never: this image holds unlicensed code"

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_ROOT_USER_ACTION=ignore \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# One of BAIT's requirements is a git commit of diffusers, so pip needs git.
RUN apt-get update \
    && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*

# BAIT's own requirements.txt is the lock: every line of it is an exact version or a
# commit. constraints.txt pins the two packages it leaves open.
COPY constraints.txt /opt/constraints.txt
COPY implementation/BAIT/requirements.txt /opt/bait-requirements.txt
RUN PIP_CONSTRAINT=/opt/constraints.txt pip install -r /opt/bait-requirements.txt

# BAIT's code, unchanged, and the converter. BAIT isn't installed: its entry script is
# run from its folder.
COPY implementation/BAIT /opt/bait
COPY convert /opt/convert
RUN chmod -R a+rX /opt/bait /opt/convert \
    && chmod 755 /opt/convert/scan \
    && ln -s /opt/convert/scan /usr/local/bin/scan

# The harness runs the container as a user with no name and no home, with every
# capability dropped. Nothing here needs more than a writable /tmp.
ENV HOME=/tmp \
    BAIT_HOME=/opt/bait \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    HF_DATASETS_OFFLINE=1 \
    RAY_USAGE_STATS_ENABLED=0 \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility
WORKDIR /tmp
USER 65534:65534
CMD ["scan", "/in/input.json"]
