FSDP バックエンドを使用したモデルの追加
======================================

最終更新日: 2025/02/09。

モデル
--------------------------

原則として、当社の FSDP バックエンドは任意の HF モデルをサポート可能であり、`third_party/vllm` 内の `hf_weight_loader.py` を使用してアクターモデルの重みを vLLM と同期できます。しかし、`hf_weight_loader` は同期中にモデルの完全な `state_dict` を収集するため、OOM (Out of Memory) を引き起こす可能性があります。ピークメモリ使用量を削減するために、モデルのパラメータをレイヤーごと（層ごと）に収集する `dtensor_weight_loader` の使用を推奨します。`dtensor_weight_loader.py` (場所: `third_party/vllm` 内) では、以下のモデルに対するサポートが既に追加されています。

-   ``GPT2LMHeadModel``
-   ``LlamaForCausalLM``
-   ``LLaMAForCausalLM``
-   ``MistralForCausalLM``
-   ``InternLMForCausalLM``
-   ``AquilaModel``
-   ``AquilaForCausalLM``
-   ``Phi3ForCausalLM``
-   ``GemmaForCausalLM``
-   ``Gemma2ForCausalLM``
-   ``GPTBigCodeForCausalLM``
-   ``Starcoder2ForCausalLM``
-   ``Qwen2ForCausalLM``
-   ``DeepseekV2ForCausalLM``

vLLM でサポートされているモデルの `dtensor_weight_loader` を実装するには、以下の Gemma モデルのガイドラインに従ってください。

1.  vLLM モデルクラスから ``load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]])`` をコピーし、`dtensor_weight_loaders.py` に貼り付けます。
2.  引数を ``(actor_weights: Dict, vllm_model: nn.Module)`` に変更します。
3.  `self` を `vllm_model` に置き換えます。
4.  各 ``param = params_dict[name]`` の前に ``local_loaded_weight = redistribute_dtensor(param_name=name, loaded_weights=loaded_weight)`` を追加し、以下の重みロード処理を `local_loaded_weight` を使用するように変更します。
5.  実装した dtensor ウェイトローダーを ``__MODEL_DTENSOR_WEIGHT_LOADER_REGISTRY__`` に登録します。

.. code-block:: diff

    - def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]):
    + def gemma_dtensor_weight_loader(actor_weights: Dict, vllm_model: nn.Module) -> nn.Module:
        stacked_params_mapping = [
            # (param_name, shard_name, shard_id)
            ("qkv_proj", "q_proj", "q"),
            ("qkv_proj", "k_proj", "k"),
            ("qkv_proj", "v_proj", "v"),
            ("gate_up_proj", "gate_proj", 0),
            ("gate_up_proj", "up_proj", 1),
        ]
    -   params_dict = dict(self.named_parameters())
    +   params_dict = dict(vllm_model.named_parameters())
        loaded_params = set()
    -   for name, loaded_weight in weights:
    +   for name, loaded_weight in actor_weights.items():
            for (param_name, shard_name, shard_id) in stacked_params_mapping:
                if shard_name not in name:
                    continue
                name = name.replace(shard_name, param_name)
                # Skip loading extra bias for GPTQ models.
                if name.endswith(".bias") and name not in params_dict:
                    continue
    +           local_loaded_weight = redistribute_dtensor(param_name=name, loaded_weights=loaded_weight)
                param = params_dict[name]
                weight_loader = param.weight_loader
    -           weight_loader(param, loaded_weight, shard_id)
    +           weight_loader(param, local_loaded_weight.to(dtype=param.dtype), shard_id)
                break
            else:
                # lm_head is not used in vllm as it is tied with embed_token.
                # To prevent errors, skip loading lm_head.weight.
                if "lm_head.weight" in name:
                    continue
                # Skip loading extra bias for GPTQ models.
                if name.endswith(".bias") and name not in params_dict:
                    continue
    +           local_loaded_weight = redistribute_dtensor(param_name=name, loaded_weights=loaded_weight)
                param = params_dict[name]
                weight_loader = getattr(param, "weight_loader",
                                        default_weight_loader)
    -           weight_loader(param, loaded_weight)
    +           weight_loader(param, local_loaded_weight.to(dtype=param.dtype))
            loaded_params.add(name)
        unloaded_params = params_dict.keys() - loaded_params
        if unloaded_params:
            raise RuntimeError(
                "Some weights are not initialized from checkpoints: "
                f"{unloaded_params}")