# DeepSeek 671b のトレーニング

最終更新日: 2025/08/20。

verl は Megatron を統合し、`Qwen3-235B-A22B` や `deepseek-ai/DeepSeek-V3` のような大規模 MoE モデルをサポートします。これはコミュニティによる継続的な取り組みです。

コミュニティは、verl でより大きなモデルを扱えるようにするために、以下の機能と最適化を追加しました。
- ロールアウトとトレーニング間のテンソルごとの重み再シャーディング
- Megatron 経由で有効化されたコンテキスト並列処理とエキスパート並列処理
- Megatron のための動的バッチサイズ（シーケンスバランス）
- Ray 関連のシリアル化オーバーヘッドの削減
- オプティマイザのオフロード、再計算、および効率的なカーネル
- さまざまなデバッグメトリクスとユーティリティ
- ハイブリッドオプティマイザ

また、Megatron バックエンドでサポートされるモデルのリストが広がりました。
- DeepSeek-V3
- Moonlight
- Qwen3
- Qwen2.5-VL (近日マージ予定)
- Qwen2
- Mixtral

## 始めるにあたって (Getting Started)

### 準備 (preparation)
Megatron 依存関係があらかじめビルドされた推奨イメージは `verlai/verl:app-verl0.4-vllm0.8.5-mcore0.13.0-preview` です。これは [docker/verl0.4-cu124-torch2.6-fa2.7.4/Dockerfile.app.vllm.mcore0.13.preview](https://github.com/volcengine/verl/blob/main/docker/verl0.4-cu124-torch2.6-fa2.7.4/Dockerfile.app.vllm.mcore0.13.preview) の Dockerfile を使用してビルドされています。

このイメージは Hopper GPU（DeepEP 使用）でビルドされています。A100 のような None-Hopper GPU はサポートしていません。A100 で動作させるには DeepEP を再インストールする必要があるかもしれません。

`OFFLOAD_FRACTION=1` を使用すると、システムの最小要件が引き下げられます。DeepSeek-V3 の場合は最短 96 基の H20 (96GB) GPU、Qwen3-235B-A22B の場合は最短 32 基の H20 (96GB) GPU で実行可能です。ただし、この構成ではノードあたり 1.6TB の CPU メモリを使用します。CPU メモリが不足した場合や、より速いトレーニング速度が必要な場合は、ノードを追加できます。

### DeepSeek 671b

DeepSeek-V3 671b に関しては、[examples/grpo_trainer/run_deepseek671b_math_megatron_96gb.sh](https://github.com/volcengine/verl/blob/main/examples/grpo_trainer/run_deepseek671b_math_megatron_96gb.sh) を参照してください。

RL トレーニング中は MTP および量子化 (quantilization) は無効になります。

ご自身のプロジェクトをトレーニングするには、利用可能な GPU の数に基づいて以下の環境変数を設定してください。これらは推奨設定であり、特定のハードウェアに応じて調整可能です。
| num gpus | NNODES | TP | PP | EP | OFFLOAD_FRACTION | OFFLOAD_OPTIM | LAST_LAYER |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 96 | 12 | 8 | 12 | 8 | 1. | False | 6 |
| 128 | 16 | 8 | 16 | 8 | 0.5 | True | 1 |
| 256 | 32 | 8 | 16 | 8 | 0. | True | 1 |
| 512 | 64 | 1 | 16 | 32 | 0 | True | 1 |

### Qwen3 235b

Qwen3-235b に関しては、[examples/grpo_trainer/run_qwen3-235b_megatron_96gb.sh](https://github.com/volcengine/verl/blob/main/examples/grpo_trainer/run_qwen3-235b_megatron_96gb.sh) を参照してください。

ご自身のプロジェクトをトレーニングするには、利用可能な GPU の数に基づいて以下の環境変数を設定してください。これらは推奨設定であり、特定のハードウェアに応じて調整可能です。
| num gpus | NNODES | TP | PP | EP | OFFLOAD_FRACTION | OFFLOAD_OPTIM | LAST_LAYER |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 32 | 4 | 4 | 8 | 4 | 1. | False | 6 |
| 64 | 8 | 4 | 8 | 4 | 0.5 | True | 6 |
| 128 | 16 | 4 | 8 | 4 | 0 | True | 6 |
| 256 | 32 | 4 | 8 | 4 | 0 | True | 6 |

### ベンチマーク (Benchmark)
DeepSeek / Qwen3-235B のベンチマーク結果を以下に示します。すべての構成は、GPUの数に基づく推奨設定と一致しています。

| model | num gpus | mean response length | rollout time(s) | GPU memory(GB) | CPU memory(GB) | MFU | step time(s) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| DeepSeek 671b | 96 | 1960 | 1050 | 66 | 1500 | 0.19 | 1700 |

### Qwen3-30B-A3B MOE

Qwen3-30b に関しては、[examples/grpo_trainer/run_qwen3moe-30b_megatron_96gb.sh](https://github.com/volcengine/verl/blob/main/examples/grpo_trainer/run_qwen3moe-30b_megatron_96gb.sh) を参照してください。

ご自身のプロジェクトをトレーニングするには、利用可能な GPU の数に基づいて以下の環境変数を設定してください。これらは推奨設定であり、特定のハードウェアに応じて調整可能です。
| num gpus | NNODES | TP | PP | EP | OFFLOAD_FRACTION | OFFLOAD_OPTIM | MFU |
| --- | --- | --- | --- | --- | --- | --- | --- | 
| 8 | 1 | 1 | 1 | 8 | 1. | True | 0.4 |
| 16 | 2 | 1 | 1 | 8 | 1. | True | 0.37 |
| 32 | 4 | 1 | 1 | 8 | 1. | True | 0.31 |


## 今後の最適化 (Upcoming Optimizations)

コミュニティは大規模 MoE モデルの最適化を引き続き進めており、現在進行中の取り組みには以下が含まれます。
- メモリ消費量のさらなる最適化、さまざまなマシンタイプに対応する推奨/調整済み構成の提供
- 長いコンテキストの RL トレーニングパフォーマンスの最適化
- SGLang x Megatron によるパフォーマンス改善

コミュニティの皆様による試行錯誤と verl の改善への貢献を歓迎します。[slack](https://join.slack.com/t/verlgroup/shared_invite/zt-2w5p9o4c3-yy0x2Q56s_VlGLsJ93A6vA)/[wechat](https://raw.githubusercontent.com/eric-haibin-lin/verl-community/refs/heads/main/WeChat.JPG)/[Github issues](https://github.com/volcengine/verl/issues/708) でぜひご連絡ください！

## 謝辞 (Acknowledgement)
@vermouth1992 @ISEEKYAN @ETOgaosion @yzlnew @ShareLer @BearBiscuit05 @ccclyu @ann-qin-lu @SwordFaith @zzong2006 @zhaochenyang20 @ocss884 @eric-haibin-lin @chenhaiq @techkang