# DLNNE Backend

dlNNE backend for Triton Inference Server using Python.

## Installation

```bash
git clone https://github.com/zhourunyu/dlnne_backend.git
mv dlnne_backend /opt/tritonserver/backends/dlnne
```

The tritonserver should be built with [Python backend](https://github.com/triton-inference-server/python_backend) using the same Python version as the one that installed Hamming SDK.

Activate Hamming SDK before running the server or exporting models:

```bash
source /usr/local/dlgpu/sdk/env.sh
```

## Exporting Models

Use `export.py` to convert ONNX models into serialized dlNNE engine files:

```bash
python export.py \
    --onnx resnet50.onnx \
    --save-engine resnet50.engine \
    --inputs input:1,3,224,224 \
    --max-batch-size 16
```

## Model Repository

The model repository should be organized as follows:

```model_repository/
├── resnet50/
│   ├── 1/
│   │   └── resnet50.engine
│   └── config.pbtxt
├── ...
```

Example `config.pbtxt`:

```
backend: "dlnne"

# match the max-batch-size when building the engine
max_batch_size: 16
dynamic_batching {}

# input/output configuration, should be consistent with the model
input [
    {
        name: "input"
        data_type: TYPE_FP32
        dims: [ 3, 224, 224 ]
    }
]
output [
    {
        name: "output"
        data_type: TYPE_FP32
        dims: [ 1000 ]
    }
]

# each instance group will be assigned to a separate GPU device
instance_group [
    {
        count: 1
        kind: KIND_MODEL
    }
]
```

For more details, please refer to the [Model Configuration](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/model_configuration.html) documentation.

## Running the Server

```bash
export CUDA_VISIBLE_DEVICES=0,1 # specify GPUs to use
/opt/tritonserver/bin/tritonserver --model-repository=/path/to/model_repository
```
