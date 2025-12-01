Data インターフェース
=========================

最終更新日: 05/19/2025 (API docstrings は自動生成されています)。

`DataProto` はデータ交換のためのインターフェースです。

`:class:\`verl.DataProto\`\` クラスは、2つの主要なメンバーを含んでいます。

- batch: 実際のデータ格納用の `:class:\`tensordict.TensorDict\`\` オブジェクト
- meta\_info: 追加のメタ情報を含む `:class:\`Dict\`\`

TensorDict
~~~~~~~~~~~~

`:attr:\`DataProto.batch\`\` は、PyTorch エコシステム内のプロジェクトである `:class:\`tensordict\`\` に基づいています。
`TensorDict` は、テンソルを格納するための辞書（dict）のようなコンテナです。`TensorDict` をインスタ化するには、キーと値のペア、およびバッチサイズを指定する必要があります。

.. code-block:: python

    >>> import torch
    >>> from tensordict import TensorDict
    >>> tensordict = TensorDict({"zeros": torch.zeros(2, 3, 4), "ones": torch.ones(2, 3, 5)}, batch_size=[2,])
    >>> tensordict["twos"] = 2 * torch.ones(2, 5, 6)
    >>> zeros = tensordict["zeros"]
    >>> tensordict
    TensorDict(
    fields={
        ones: Tensor(shape=torch.Size([2, 3, 5]), device=cpu, dtype=torch.float32, is_shared=False),
        twos: Tensor(shape=torch.Size([2, 5, 6]), device=cpu, dtype=torch.float32, is_shared=False),
        zeros: Tensor(shape=torch.Size([2, 3, 4]), device=cpu, dtype=torch.float32, is_shared=False)},
    batch_size=torch.Size([2]),
    device=None,
    is_shared=False)

`TensorDict` のバッチサイズに沿ってインデックス指定を行うことも可能です。`TensorDict` の内容はまとめて操作することもできます。

.. code-block:: python

    >>> tensordict[..., :1]
    TensorDict(
    fields={
        ones: Tensor(shape=torch.Size([1, 3, 5]), device=cpu, dtype=torch.float32, is_shared=False),
        twos: Tensor(shape=torch.Size([1, 5, 6]), device=cpu, dtype=torch.float32, is_shared=False),
        zeros: Tensor(shape=torch.Size([1, 3, 4]), device=cpu, dtype=torch.float32, is_shared=False)},
    batch_size=torch.Size([1]),
    device=None,
    is_shared=False)
    >>> tensordict = tensordict.to("cuda:0")
    >>> tensordict = tensordict.reshape(6)

`:class:\`tensordict.TensorDict\`\` の使用方法についての詳細は、公式の tensordict_ ドキュメントを参照してください。

.. _tensordict: https://pytorch.org/tensordict/overview.html


コア API
~~~~~~~~~~~~~~~~~

.. autoclass::  verl.DataProto
   :members: to, select, union, make_iterator, concat