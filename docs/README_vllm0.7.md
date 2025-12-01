# 升级到 vLLM >= 0.7

注意：verl + vLLM 0.8.3 现已稳定。请参阅 ``docs/README_vllm0.8.md`` 以获取升级指南。

## 安装

注意：截至撰写本文时，verl + vLLM 0.7.x 支持使用 **FSDP** 进行训练，以及使用 **vLLM** 进行 rollout（执行 rollout 阶段，如采样生成）。

```
# 创建 conda 环境
conda create -n verl python==3.10
conda activate verl

# 安装 verl
git clone https://github.com/volcengine/verl.git
cd verl
pip3 install -e .

# 安装最新稳定版本的 vLLM
pip3 install vllm==0.7.3 

# 安装 flash-attn
pip3 install flash-attn --no-build-isolation

```

请注意，如果你要安装较低版本的 vLLM（0.7.0、0.7.1、0.7.2），则在执行上述步骤后，需要手动对 vLLM 进行一些小修改（位于安装后的 ``/path/to/site-packages/vllm/`` 路径下）：

- ``vllm/distributed/parallel_state.py``：删除下面的断言（assertion）代码：

```
if (world_size
        != tensor_model_parallel_size * pipeline_model_parallel_size):
    raise RuntimeError(
        f"world_size ({world_size}) is not equal to "
        f"tensor_model_parallel_size ({tensor_model_parallel_size}) x "
        f"pipeline_model_parallel_size ({pipeline_model_parallel_size})")

```

- ``vllm/executor/uniproc_executor.py``：将 ``local_rank = rank`` 改为 ``local_rank = int(os.environ["LOCAL_RANK"])``
- ``vllm/model_executor/model_loader/weight_utils.py``：删除 ``torch.cuda.empty_cache()`` 函数调用（位于 ``pt_weights_iterator`` 函数中）

## 功能特性

### 使用 CUDA Graph

安装完成后，使用 FSDP 作为训练后端的示例即可运行。默认情况下，``enforce_eager`` 设置为 ``True``，这会禁用 CUDA Graph。为充分利用 vLLM >= 0.7 的 CUDA Graph 和睡眠模式（sleep mode），请在 bash 脚本中添加以下行：

```
actor_rollout_ref.rollout.enforce_eager=False \
actor_rollout_ref.rollout.free_cache_engine=True \

```

对于典型的作业（如 ``examples/ppo_trainer/run_qwen2-7b_seq_balance.sh``），使用 vLLM 0.7.0 时，rollout 生成时间约为 85 秒。通过启用 CUDA Graph，可以进一步将生成时间缩短至 62 秒。

**注意：** 目前，如果在 vLLM >= 0.7 中，``SamplingParams`` 的 ``n`` 参数大于 1，则在使用 vLLM 的 V0 引擎时，可能存在 rollout 生成时间稳定性问题（某些迭代的生成时间会出现突发性增加）。

### 使用 vLLM V1 引擎

使用 vLLM V1 引擎可以避免上述不稳定性问题，并获得额外性能提升。要使用 V1 引擎，首先卸载之前安装的 vLLM，然后按照以下步骤安装较新版本。

```
git clone https://github.com/vllm-project/vllm.git
cd vllm
git checkout 2275784
sed -i "903a\    data_parallel_size = world_size // pipeline_model_parallel_size // tensor_model_parallel_size" ./vllm/distributed/parallel_state.py
VLLM_USE_PRECOMPILED=1 pip install --editable .
```

然后，通过设置 ``export VLLM_USE_V1=1`` 来启用 V1 引擎。在一些基准测试中，V1 引擎比 vLLM V0 引擎展现出 1.5 倍的速度提升。vLLM V1 引擎的稳定支持可在 verl 主分支上使用。