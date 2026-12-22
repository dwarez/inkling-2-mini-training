FROM nvidia/cuda:13.0.2-runtime-amzn2023@sha256:c3febfbe693ec1fbf2efda15e3f47e4339d4de70e102d572e6cb2d1b871ac18e

ARG EFA_VERSION=1.52.0
ARG VLLM_COMMIT=f07ca06331e194be6b7ef56504f38a0f258535ee
ARG VLLM_VERSION=0.35.0rc1.dev499+gf07ca0633
ARG TRL_COMMIT=824212f7deade042aab585f5be12088ee2007c74

ENV PYTHONUNBUFFERED=1 \
    LANG=C.UTF-8 \
    LC_ALL=C.UTF-8 \
    CUDA_HOME=/usr/local/cuda \
    VIRTUAL_ENV=/opt/venv \
    PATH="/opt/venv/bin:/opt/amazon/efa/bin:/usr/local/cuda/bin:${PATH}" \
    LD_LIBRARY_PATH="/opt/amazon/ofi-nccl/lib64:/opt/amazon/efa/lib64:/usr/local/cuda/lib64:${LD_LIBRARY_PATH}"

RUN dnf install -y --allowerasing \
        python3.12 python3.12-devel gcc gcc-c++ make tar gzip findutils which util-linux \
        cuda-nvcc-13-0 cuda-cudart-devel-13-0 cuda-driver-devel-13-0 libcurand-devel-13-0 \
    && ln -sf "$(ls /usr/local/cuda/lib64/libcudart.so.* | head -1)" /usr/local/cuda/lib64/libcudart.so \
    && ldconfig \
    && dnf clean all

RUN mkdir /tmp/efa && cd /tmp/efa \
    && curl -fsSL https://efa-installer.amazonaws.com/aws-efa-installer-${EFA_VERSION}.tar.gz | tar xz \
    && cd aws-efa-installer \
    && ./efa_installer.sh -y --skip-kmod --skip-limit-conf --no-verify --disable-ngc \
    && cd / && rm -rf /tmp/efa \
    && dnf clean all

COPY --from=ghcr.io/astral-sh/uv:0.13.13@sha256:b22461f453ec935bce4a4c3f81f6a0b108868936a28d19ba268187a561bb27af /uv /usr/local/bin/uv

RUN uv venv --python python3.12 /opt/venv \
    && uv pip install --no-cache --extra-index-url https://wheels.vllm.ai/${VLLM_COMMIT} \
        "vllm==${VLLM_VERSION}" \
        "trl @ https://github.com/huggingface/trl/archive/${TRL_COMMIT}.tar.gz" \
        transformers==5.25.1 \
        peft==0.22.0 \
        accelerate==1.16.0 \
        scipy

WORKDIR /workspace
CMD ["bash"]
