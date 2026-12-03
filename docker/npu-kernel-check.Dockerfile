FROM quay.io/ascend/cann:9.2.0-910b-ubuntu22.04-py3.12@sha256:1aa49ce50f857ff6e1133969440227d50538ae76ffac53642443176f8e8b0a3c

SHELL ["/bin/bash", "--login", "-c"]
ARG SGLANG_KERNEL_NPU_TAG=2026.11.0.post18
RUN git clone --depth 1 --branch "${SGLANG_KERNEL_NPU_TAG}" --recurse-submodules \
    https://github.com/sgl-project/sgl-kernel-npu.git /tmp/sgl-kernel-npu
WORKDIR /tmp/sgl-kernel-npu
RUN bash scripts/npu_ci_install_dependency.sh --cann-version 9.2.0
RUN python3 - <<'PY'
from pathlib import Path

source = Path("python/sgl_kernel_npu/build_tools/third_party.py")
original = source.read_text()
before = '"2201": "ascend910_93"'
after = '"2201": "ascend910b"'
assert original.count(before) == 1
source.write_text(original.replace(before, after))
PY
ENV TORCH_DEVICE_BACKEND_AUTOLOAD=0
RUN source /usr/local/Ascend/ascend-toolkit/set_env.sh && \
    export LD_LIBRARY_PATH="${ASCEND_HOME_PATH}/runtime/lib64/stub:${ASCEND_HOME_PATH}/aarch64-linux/devlib:${LD_LIBRARY_PATH}" && \
    bash build.sh -a deepep Ascend910B1
RUN source /usr/local/Ascend/ascend-toolkit/set_env.sh && \
    export LD_LIBRARY_PATH="${ASCEND_HOME_PATH}/runtime/lib64/stub:${ASCEND_HOME_PATH}/aarch64-linux/devlib:${LD_LIBRARY_PATH}" && \
    bash build.sh -a attentions
RUN source /usr/local/Ascend/ascend-toolkit/set_env.sh && \
    export LD_LIBRARY_PATH="${ASCEND_HOME_PATH}/runtime/lib64/stub:${ASCEND_HOME_PATH}/aarch64-linux/devlib:${LD_LIBRARY_PATH}" && \
    bash build.sh -a memory-saver
RUN source /usr/local/Ascend/ascend-toolkit/set_env.sh && \
    export LD_LIBRARY_PATH="${ASCEND_HOME_PATH}/runtime/lib64/stub:${ASCEND_HOME_PATH}/aarch64-linux/devlib:${LD_LIBRARY_PATH}" && \
    python3 setup.py --arch-version 2201 --ops all --artifact wheel --jobs 4
RUN python3 -m pip install --no-deps output/*.whl && \
    python3 -m pip show sgl-kernel-npu deep-ep attentions torch-memory-saver
