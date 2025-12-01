# verl における FP8 ロールアウト

最終更新日: 2025/11/19

本ドキュメントでは、verl 内で vLLM 推論バックエンドを使用した FP8 ロールアウトについて紹介します。

FP8 ロールアウトを強化学習（reinforcement learning）で有効にするため、いくつかの vLLM 関数をモンキーパッチ（monkey patch）します。
1. **`load_weights`**: 高精度フォーマットから FP8 へのモデルウェイトのオンザフライ量子化を有効にするためのカスタム `load_weights` 関数。
2. **`process weights after loading`**: 量子化後のモデルウェイトのロードを処理するために、`vllm.model_executor.layers.quantization.fp8.Fp8LinearMethod.process_weights_after_loading` 関数を置き換えます。

## サポートマトリックス
- ロールアウト用の FP8 ブロックワイズ量子化
  - Deepseek で使用されています。これは、アクティベーションに対して 1x128 量子化、モデルウェイトに対して 128x128 量子化を使用します。
- 密（Dense）モデルおよび MoE モデル
- 非同期ロールアウトインターフェース
- vLLM 0.10.x および vLLM 0.11
- FSDP および Megatron トレーニングバックエンド

## 実験と結果

### Qwen3-8B-Base 密モデル

**設定**
- DAPO レシピ。AIME24 オンライン検証。
- vLLM(FP8 spmd ロールアウト) + FSDP
  - SPMD ロールアウトは非推奨（deprecated）になったため、FP8 SPMD ロールアウトは削除したことに注意してください。
- プロンプトバッチサイズ 32、n=16。
- ロールアウトバッチサイズ: 32\*3\*16
- `Train_batch_size` & `ppo_mini_batch_size` 32
- 最大応答長 20K
- トークンレベル TIS、C=2
- 8\*H100
- vLLM 0.10.0+CUDA 12.6 対 vLLM 0.11.0+CUDA 12.9

**精度（Accuracy）**
![Qwen3-8b-base_fp8_acc](
https://github.com/Agoniii/verl/blob/xueh/fp8_pr_images/docs/advance/images/Qwen3-8b-base_fp8_acc.png?raw=true)
*濃い緑: BF16、オレンジ: FP8 ロールアウト + トークンレベル TIS、薄い緑: TIS なしの FP8 ロールアウト*

結果と考察:
- TIS を使用すると、FP8 ロールアウトは BF16 と一致します。
- TIS が有効になっていない場合、明らかな精度低下が見られます。
- 誤り率（mismatch kl）は高くなりますが、トレーニング期間全体で許容範囲内です。

**パフォーマンス**

![Qwen3-8b-base_fp8_rollout_perf](
https://github.com/Agoniii/verl/blob/xueh/fp8_pr_images/docs/advance/images/Qwen3-8b-base_fp8_rollout_perf.png?raw=true)
*緑: BF16、オレンジ: FP8 ロールアウト + CUDA12.6 + DeepGemm、紫: FP8 ロールアウト + CUDA 12.9 + DeepGemm*

結果と考察:
- FP8 ロールアウトは、CUDA 12.6 + DeepGemm で約 12% のロールアウト速度向上をもたらします。
- CUDA 12.9 にアップグレードすると、速度向上は最大で約 18% になります。

### Qwen3-30B-A3B-Base MoE モデル

**設定**
- DAPO レシピ。AIME24 オンライン検証。
- FP8 非同期ロールアウト、vLLM+FSDP
- プロンプトバッチサイズ 32
- ロールアウトバッチサイズ: 32\*3\*16
- `Train_batch_size` & `ppo_mini_batch_size` 32
- 最大応答長 20K
- トークンレベル TIS、C=2
- 2\*8*H100
- vLLM 0.10.0+CUDA 12.6

`recipe/dapo/run_dapo_qwen3_moe_30b_vllm_fp8_rollout.sh` を参照してください。

**精度（Accuracy）**
![Qwen3-30b-a3b_fp8_acc](
https://github.com/Agoniii/verl/blob/xueh/fp8_pr_images/docs/advance/images/Qwen3-30b-a3b_fp8_acc.png?raw=true)
*グレー: BF16 + トークンレベル TIS、赤: FP8 ロールアウト + トークンレベル TIS*

結果と考察:
- MoE の場合、ロールアウトとトレーニングの分布の不一致（mismatch）は一般的に高くなります。
- BF16 においてもロールアウト補正が必要になります。
- トークンレベル TIS を使用した FP8 ロールアウトは BF16 と一致します。

**パフォーマンス**

![Qwen3-30b-a3b_fp8_perf](
https://github.com/Agoniii/verl/blob/xueh/fp8_pr_images/docs/advance/images/Qwen3-30b-a3b_fp8_perf.png?raw=true)
*グレー: BF16 + トークンレベル TIS、赤: FP8 ロールアウト + トークンレベル TIS​*

結果と考察:
- FP8 ロールアウト: 35% を超えるロールアウト速度向上
- CUDA 12.9 ではさらなるパフォーマンス向上が期待されます。

## 使用方法

FP8 は、設定ファイル `verl/trainer/config/ppo_megatron_trainer.yaml` で有効にできます。

```yaml
  rollout:
    quantization: "fp8"
```

または、コマンドラインで有効にすることもできます。
- `actor_rollout_ref.rollout.quantization=fp8`

`recipe/dapo/run_dapo_qwen3_moe_30b_vllm_fp8_rollout.sh` を参照してください。

## 今後の予定

- SGLang で FP8 ロールアウトをサポートするための別の PR を出します。
- Megatron で FP8 トレーニングを有効にする予定です。