# vLLM >= 0.7 へのアップグレード

注意: verl+vllm 0.8.3 が安定版になりました。アップグレードガイドについては、``docs/README_vllm0.8.md`` を参照してください。

## インストール

注意: 本稿執筆時点において、verl+vllm 0.7.x はトレーニングに **FSDP** を、ロールアウトに **vLLM** をサポートしています。

```
# conda 環境の作成
conda create -n verl python==3.10
conda activate verl

# verl のインストール
git clone https://github.com/volcengine/verl.git
cd verl
pip3 install -e .

# vLLM の最新安定バージョンのインストール
pip3 install vllm==0.7.3 

# flash-attn のインストール
pip3 install flash-attn --no-build-isolation

```

vLLM のより低いバージョン（0.7.0, 0.7.1, 0.7.2）をインストールする場合は、上記のステップの後、vLLM（インストール後の `/path/to/site-packages/vllm`）に対して手動でいくつかの小さなパッチを適用する必要があります。

- vllm/distributed/parallel_state.py: 以下の `assert` 文を削除します。

```
if (world_size
        != tensor_model_parallel_size * pipeline_model_parallel_size):
    raise RuntimeError(
        f"world_size ({world_size}) is not equal to "
        f"tensor_model_parallel_size ({tensor_model_parallel_size}) x "
        f"pipeline_model_parallel_size ({pipeline_model_parallel_size})")

```

- vllm/executor/uniproc_executor.py: `local_rank = rank` を `local_rank = int(os.environ["LOCAL_RANK"])` に変更します。
- vllm/model_executor/model_loader/weight_utils.py: `pt_weights_iterator` 内の `torch.cuda.empty_cache()` を削除します。

## 機能

### CUDA グラフの使用

インストール後、FSDP をトレーニングバックエンドとして使用する例を実行できます。デフォルトでは `enforce_eager` が `True` に設定されており、これにより CUDA グラフが無効になります。cuda グラフと vLLM>=0.7 のスリープモードを活用するには、bash スクリプトに次の行を追加します。

```
actor_rollout_ref.rollout.enforce_eager=False \
actor_rollout_ref.rollout.free_cache_engine=True \

```

`examples/ppo_trainer/run_qwen2-7b_seq_balance.sh` のような典型的なジョブでは、vLLM0.7.0 を使用した場合、ロールアウト生成時間は 85 秒でした。cudagraph を有効にすると、生成時間はさらに 62 秒に短縮されます。

**注意:** 現在、vLLM>=0.7 で `SamplingParams` の `n` が 1 より大きい場合、vLLM の V0 エンジンを使用しているロールアウト生成時間の安定性に関して、パフォーマンス上の問題が発生する可能性があります（一部のイテレーションで生成時間が急増する）。

### vLLM V1 エンジンの使用

vLLM V1 エンジンを使用することで、不安定な問題を回避し、さらなるパフォーマンス向上を達成できます。V1 エンジンを使用するには、まず以前インストールした vLLM をアンインストールし、その後、以下の手順に従って新しいバージョンをインストールします。

```
git clone https://github.com/vllm-project/vllm.git
cd vllm
git checkout 2275784
sed -i "903a\    data_parallel_size = world_size // pipeline_model_parallel_size // tensor_model_parallel_size" ./vllm/distributed/parallel_state.py
VLLM_USE_PRECOMPILED=1 pip install --editable .
```

その後、`export VLLM_USE_V1=1` を設定することで V1 エンジンを有効にできます。一部のベンチマークテストでは、V1 エンジンは vLLM V0 エンジンと比較して 1.5 倍の速度向上を示すことが確認されています。
vLLM V1 エンジンの安定したサポートは、verl main で利用可能です。