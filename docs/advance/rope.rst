RoPE スケーリングの上書き
=======================================

最終更新日: 05/14/2025.

`Qwen/Qwen2.5-7B-Instruct <https://huggingface.co/Qwen/Qwen2.5-7B-Instruct#processing-long-texts>`_ のような一部のモデルは RoPE スケーリングをサポートしていますが、その設定が `config.json` ファイルで定義されていません。
たとえば、このモデルは次の設定をサポートしています。

.. code:: python

    {
        ...,
        "rope_scaling": {
            "factor": 4.0,
            "original_max_position_embeddings": 32768,
            "type": "yarn"
        }
    }



このようなモデルでより長いコンテキストをサポートするために、トレーナーを開始するときにモデルの設定を上書きする必要があります。

PPO の例:

.. code:: bash

    +actor_rollout_ref.model.override_config.rope_scaling.type=yarn \
    +actor_rollout_ref.model.override_config.rope_scaling.factor=4.0 \
    +actor_rollout_ref.model.override_config.rope_scaling.original_max_position_embeddings=32768 \


そして、クリティックモデルの場合

.. code:: bash

    +critic.model.override_config.rope_scaling.type=yarn \
    +critic.model.override_config.rope_scaling.factor=4.0 \
    +critic.model.override_config.rope_scaling.original_max_position_embeddings=32768 \