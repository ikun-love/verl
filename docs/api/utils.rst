ユーティリティ
==============

最終更新日: 05/19/2025 (API docstrings は自動生成されています)。

このセクションでは、VERL ライブラリ内のユーティリティ関数とクラスについて説明します。

Python 関数ユーティリティ
------------------------------

.. automodule:: verl.utils.py_functional
   :members: append_to_dict

ファイルシステムユーティリティ
------------------------

.. automodule:: verl.utils.fs
   :members: copy_to_local

トラッキングユーティリティ
---------------------

.. automodule:: verl.utils.tracking
   :members: Tracking

メトリクスユーティリティ
---------------------

.. automodule:: verl.utils.metric
   :members: reduce_metrics

チェックポイント管理
------------------------

.. automodule:: verl.utils.checkpoint.checkpoint_manager
   :members: find_latest_ckpt_path

.. automodule:: verl.utils.checkpoint.fsdp_checkpoint_manager
   :members: FSDPCheckpointManager

データセットユーティリティ
---------------------

.. automodule:: verl.utils.dataset.rl_dataset
   :members: RLHFDataset, collate_fn

Torch 関数ユーティリティ
-----------------------------

.. automodule:: verl.utils.torch_functional
   :members: get_constant_schedule_with_warmup, masked_whiten, masked_mean, logprobs_from_logits

シーケンス長バランシング
----------------------------

.. automodule:: verl.utils.seqlen_balancing
   :members: get_reverse_idx, rearrange_micro_batches

Ulysses ユーティリティ
--------------------

.. automodule:: verl.utils.ulysses
   :members: gather_outputs_and_unpad, ulysses_pad_and_slice_inputs

FSDP ユーティリティ
------------------

.. automodule:: verl.utils.fsdp_utils
   :members: get_fsdp_wrap_policy, get_init_weight_context_manager, init_fn, load_fsdp_model_to_gpu, load_fsdp_optimizer, offload_fsdp_model_to_cpu, offload_fsdp_optimizer,

デバッグユーティリティ
-------------------

.. automodule:: verl.utils.profiler
   :members: log_gpu_memory_usage, GPUMemoryLogger