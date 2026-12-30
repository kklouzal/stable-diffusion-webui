# syntax=docker/dockerfile:1.7
# The image-to-video service: ComfyUI's model code as a headless engine on the same NGC PyTorch base as A1111.
ARG BASE_IMAGE
ARG COMFYUI_COMMIT=908b255d84823bcd8449ce149bdd1ef3706a6490

FROM ${BASE_IMAGE} AS engine-source
ARG COMFYUI_COMMIT
RUN git init -q /src && cd /src \
    && git fetch -q --depth 1 https://github.com/Comfy-Org/ComfyUI.git "${COMFYUI_COMMIT}" \
    && git checkout -q FETCH_HEAD && test "$(git rev-parse HEAD)" = "${COMFYUI_COMMIT}" \
    && rm -rf .git tests tests-unit script_examples blueprints docs custom_nodes/* models input output

FROM ${BASE_IMAGE} AS kernels
COPY speed/build.sh /speed/
COPY speed/kernels /speed/kernels
RUN /speed/build.sh /kernels.so

FROM ${BASE_IMAGE}
ENV PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_ROOT_USER_ACTION=ignore PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
COPY requirements.txt check-base.py /opt/video-build/
RUN --mount=type=cache,id=gb10-global-pip,target=/root/.cache/pip,sharing=locked \
    python /opt/video-build/check-base.py record /opt/video-build/base.json \
    && python -m pip install --prefer-binary -r /opt/video-build/requirements.txt \
    && python /opt/video-build/check-base.py verify /opt/video-build/base.json
RUN groupadd --gid 2323 a1111 && useradd --uid 2323 --gid 2323 --create-home --shell /bin/bash a1111 \
    && install -d -o 2323 -g 2323 /opt/video /opt/video/run && install -d /opt/video/no-web-page \
    && echo 'No web page here.' > /opt/video/no-web-page/index.html
COPY --from=engine-source /src /opt/video/engine
COPY speed/*.py /opt/video/engine/custom_nodes/gb10_speed/
COPY --from=kernels /kernels.so /opt/video/engine/custom_nodes/gb10_speed/
COPY models.py service.py /opt/video/
USER 2323:2323
WORKDIR /opt/video
CMD ["python", "service.py"]
