ARG BASE_IMAGE=muse-glimmer-1.5-30b-nvfp4-rtx5090:v5
FROM ${BASE_IMAGE}

COPY integrations/vllm/nvfp4-batch-invariant.patch /tmp/nvfp4-batch-invariant.patch
RUN patch -d /usr/local/lib/python3.14/dist-packages -p1 \
        < /tmp/nvfp4-batch-invariant.patch \
    && rm /tmp/nvfp4-batch-invariant.patch \
    && python3 -m py_compile \
        /usr/local/lib/python3.14/dist-packages/vllm/v1/attention/backends/flashinfer.py
