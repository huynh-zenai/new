* Docker build guide

`
docker build -f docker/Dockerfile -t threejs-gen:latest .
`

`
docker run --rm --gpus all --network host  --ipc=host --ulimit memlock=-1  --ulimit stack=67108864  -v $(pwd)/pipeline_service:/workspace  -v $(pwd)/configuration.yaml:/workspace/configuration.yaml  threejs-gen:latest
`

`
docker run --rm --gpus all --network host \
    --ipc=host --ulimit memlock=-1 --ulimit stack=67108864 \
    -v "$(pwd)/pipeline_service:/workspace" \
    -v "$(pwd)/configuration.yaml:/workspace/configuration.yaml" \
    -v /ephemeral/404-gen-cache:/ephemeral/404-gen-cache \
    threejs-gen:latest
`

`
docker run --rm --name miner-gpu4-7 \
    --gpus '"device=4,5,6,7"' \
    --network host \
    --ipc=host \
    --ulimit memlock=-1 \
    --ulimit stack=67108864 \
    -v "$(pwd)/pipeline_service:/workspace" \
    -v "$(pwd)/configuration.gpu4-7.yaml:/workspace/configuration.yaml" \
    -v /ephemeral/404-gen-cache:/ephemeral/404-gen-cache \
    threejs-gen:latest
`

`run.sh` starts one SGLang server and one pipeline service. It reads tensor
parallelism, model path, ports, and NCCL settings from the `sglang` block in
`configuration.yaml`; no multi-node or duplicate-worker environment variables
are required for the 4-GPU 397B setup.
