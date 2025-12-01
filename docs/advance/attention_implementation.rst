```rst
.. _attention-implementation-override:

アテンション実装の上書き
==================================

最終更新日: 10/31/2025.

デフォルトでは、VERL の FSDP ワーカーはパフォーマンス向上のため、アテンション実装として ``flash_attention_2`` を使用します。
しかし、ニーズに応じて、この設定を上書きして異なるアテンション実装を使用できるようになりました。

サポートされているアテンション実装
-----------------------------------

サポートされているアテンション実装は以下のとおりです（モデルおよびハードウェアの互換性の影響を受けます）：

- ``flash_attention_2``: 高パフォーマンスなアテンション実装（デフォルト）
- ``eager``: 標準の PyTorch アテンション実装
- ``sdpa``: Scaled Dot-Product Attention (PyTorch ネイティブ)

上書きのタイミング
----------------

以下のようなシナリオでは、アテンション実装の上書きを検討するとよいでしょう:

- **デバッグ**: より簡単なデバッグと優れたエラーメッセージのために ``eager`` を使用
- **互換性**: 一部のモデルやハードウェア構成では ``flash_attention_2`` をサポートしていない場合があります
- **メモリ制約**: 異なる実装ではメモリ特性が異なります
- **パフォーマンスチューニング**: 最適なパフォーマンスのために異なる実装をテストする

設定例
-------

Eager アテンションを使用した PPO トレーニング
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

アクター、ロールアウト、およびリファレンスモデルのアテンション実装を上書きするには:

.. code:: bash

    python3 ppo_trainer.py \
        +actor_rollout_ref.model.override_config.attn_implementation=eager \
        [その他のパラメータ...]

SDPA アテンションを使用した PPO トレーニング
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code:: bash

    python3 ppo_trainer.py \
        +actor_rollout_ref.model.override_config.attn_implementation=sdpa \
        [その他のパラメータ...]

クリティックモデルの上書き
~~~~~~~~~~~~~~~~~~~~~

クリティックモデルを含むトレーニング構成の場合、そのアテンション実装を上書きすることも可能です:

.. code:: bash

    python3 ppo_trainer.py \
        +actor_rollout_ref.model.override_config.attn_implementation=eager \
        +critic.model.override_config.attn_implementation=eager \
        [その他のパラメータ...]

YAML 設定
~~~~~~~~~~~~~~~~~~

YAML 設定ファイルでアテンション実装を指定することもできます:

.. code:: yaml

    actor_rollout_ref:
      model:
        override_config:
          attn_implementation: eager
          # その他の上書き...

    critic:  # クリティックモデルを使用する場合
      model:
        override_config:
          attn_implementation: eager
          # その他の上書き...

重要な注意点
---------------

**後方互換性**: オーバーライド設定で ``attn_implementation`` を指定しない場合、VERL は既存の設定との後方互換性を保証するため、引き続きデフォルトで ``flash_attention_2`` を使用します。

**モデルのサポート**: すべてのモデルがすべてのアテンション実装をサポートしているわけではありません。トレーニング前に、モデルが選択したアテンション実装と互換性があることを確認してください。

**パフォーマンスへの影響**: 異なるアテンション実装は、異なるパフォーマンス特性を持ちます。``flash_attention_2`` は通常最高のパフォーマンスを提供しますが、``eager`` はより優れたデバッグ機能を提供します。

**ハードウェア依存**: 一部のアテンション実装（``flash_attention_2`` など）は、特定のハードウェアや CUDA バージョンを必要とする場合があります。互換性の問題が発生した場合は、``eager`` または ``sdpa`` の使用を試みてください。

トラブルシューティング
---------------

特定のアテンション実装を使用しているときにエラーが発生した場合:

1. **モデルの互換性を確認**: 選択したアテンション実装をモデルがサポートしていることを確認します
2. **eager アテンションを試す**: デバッグのフォールバックとして ``attn_implementation=eager`` を使用します
3. **ハードウェア要件を確認**: ハードウェアがアテンション実装をサポートしていることを確認します
4. **エラーメッセージを確認**: アテンション実装のエラーは、サポートされているオプションについて明確なガイダンスを提供することがよくあります

エラー解決の例
~~~~~~~~~~~~~~~~~~~~~~~~

「flash_attention_2 is not supported」のようなエラーが表示された場合は、eager アテンションに切り替えることで解決できます:

.. code:: bash

    # デフォルトの flash_attention_2 の代わりに
    python3 ppo_trainer.py +actor_rollout_ref.model.override_config.attn_implementation=eager

この上書きにより、flash アテンションの互換性の問題を調査している間も、トレーニングを続行できます。
```