FROM pytorch/pytorch:2.3.1-cuda12.1-cudnn8-devel

ARG USE_CUDA=0
ARG TORCH_ARCH="7.0;7.5;8.0;8.6+PTX"

ENV AM_I_DOCKER=True
ENV BUILD_WITH_CUDA="${USE_CUDA}"
ENV TORCH_CUDA_ARCH_LIST="${TORCH_ARCH}"
ENV CUDA_HOME=/usr/local/cuda-12.1
ENV PATH=${CUDA_HOME}/bin:${PATH}
ENV LD_LIBRARY_PATH=${CUDA_HOME}/lib64:${LD_LIBRARY_PATH}

# ---- minor stability improvements ----
ENV DEBIAN_FRONTEND=noninteractive
ENV TZ=Asia/Tokyo
ENV PIP_ROOT_USER_ACTION=ignore
RUN ln -fs /usr/share/zoneinfo/$TZ /etc/localtime && apt-get update && apt-get install -y tzdata

# ---- install deps (gcc10 + ninja) ----
RUN apt-get install --no-install-recommends wget ffmpeg=7:* libsm6=2:* libxext6=2:* \
    git=1:* nano vim=2:* ninja-build gcc-10 g++-10 -y \
    && apt-get clean && rm -rf /var/lib/apt/lists/*

ENV CC=gcc-10
ENV CXX=g++-10

WORKDIR /home/appuser/Grounded-SAM-2
COPY . /home/appuser/Grounded-SAM-2/

# ---- Python deps ----
RUN python -m pip install --upgrade pip setuptools wheel numpy \
    opencv-python transformers supervision pycocotools addict yapf timm

# ---- install segment-anything ----
RUN python -m pip install -e .

# ---- install grounding-dino ----
ENV USE_NINJA=OFF
RUN sed -i '/compute_120/d' grounding_dino/setup.py && \
    TORCH_CUDA_ARCH_LIST="7.0;7.5;8.0;8.6+PTX" \
    python -m pip install --no-cache-dir --no-build-isolation grounding_dino/

# ---- optional: cleanup ----
RUN rm -rf /root/.cache /tmp/* /var/tmp/*