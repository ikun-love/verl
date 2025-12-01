# vLLM >= 0.8 へのアップグレード

最終更新日: 2025/05/04.

## インストール

注意: このバージョンの `verl` と vLLM 0.8 以降は、トレーニングでは **FSDP** を、ロールアウトでは **vLLM** をサポートしています。

```bash
# conda 環境を作成
conda create -n verl python==3.10
conda activate verl

# verl をインストール
git clone https://github.com/volcengine/verl.git
cd verl
pip3 install -e .

# vLLM の最新安定版をインストール
pip3 install vllm==0.8.3

# flash-attn をインストール
pip3 install flash-attn --no-build-isolation

```

`verl` + vLLM 0.8.3 の事前構築済み Docker イメージがあります。以下のコマンドで直接インポートできます。

```bash
docker pull hiyouga/verl:ngc-th2.6.0-cu126-vllm0.8.3-flashinfer0.2.2-cxx11abi0
```

## 特徴

vLLM 0.8 以降は、`verl` 内でデフォルトで CUDA グラフと V1 エンジンをサポートしています。これらの機能を有効にするには、bash スクリプトに以下の行を追加することを忘れないでください。

```bash
actor_rollout_ref.rollout.enforce_eager=False \
actor_rollout_ref.rollout.free_cache_engine=True \
```

また、環境変数が存在する場合は**削除**してください。

## 注意事項

vllm >= 0.8 に直接アップグレードした場合、一部の依存パッケージのバージョンが変更される可能性があります。以下の問題が発生した場合は、

```bash
in <module> from torch.multiprocessing.reductions import ForkingPickler ImportError: cannot import name 'ForkingPickler' from 'torch.multiprocessing.reductions' (/opt/conda/lib/python3.11/site-packages/torch/multiprocessing/reductions.py)
```

`tensordict` をバージョン 0.6.2 にアップグレードする必要があります。以下のコマンドを実行してください: `pip install tensordict==0.6.2`。