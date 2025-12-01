# レシピ: 自己対戦選好最適化 (SPPO)

最終更新日: 2025/05/28.

verl は、論文 [Self-Play Preference Optimization for Language Model Alignment](https://arxiv.org/abs/2405.00675) のコミュニティ実装レシピを提供します。SPPO は、GPT-4 からの応答や選好といった強力な外部シグナルなしに、LLM のパフォーマンスを大幅に向上させることができます。SPPO は、反復的直接選好最適化 (DPO) など他の手法で訓練されたモデルを上回ることが可能です。SPPO は理論的に強固であり、LLM が全般的で、場合によっては非推移的な選好であっても、フォン・ノイマンの勝者（すなわち、ナッシュ均衡）に収束することを保証し、複数のデータセットに対する広範な評価によって経験的に検証されています。

論文著者: [Yue Wu](https://yuewu.us/)\*, [Zhiqing Sun](https://www.cs.cmu.edu/~zhiqings/)\*, [Huizhuo Yuan](https://scholar.google.com/citations?user=8foZzX4AAAAJ)\*, [Kaixuan Ji](https://scholar.google.com/citations?user=FOoKDukAAAAJ), [Yiming Yang](https://www.cs.cmu.edu/~yiming/), [Quanquan Gu](https://web.cs.ucla.edu/~qgu/)

verl 実装者: [Yuhao Yang](https://github.com/yhyang201), [Chenyang Zhao](https://github.com/zhaochenyang20)

[[ウェブページ](https://uclaml.github.io/SPPO/)] [[Huggingface](https://huggingface.co/papers/2405.00675)] [[論文](https://arxiv.org/abs/2405.00675)][[オリジナル実装](https://github.com/uclaml/SPPO)]

## 実験の再現

私たちは MATH データセットで SPPO のパフォーマンスを評価します。Qwen2.5-7B-Instruct を初期スコア 46.6 から開始し、20 エポックの訓練後、65.6 のスコアを達成しました。これにより、私たちのモデルは [MATH リーダーボード](https://paperswithcode.com/sota/math-word-problem-solving-on-math) で上位約 20 位に位置します。verl の内部評価指標は、Qwen2.5-7B-Instruct の公式評価方法と完全には一致しない場合があることに注意が必要です。したがって、一貫性と公平な比較のために、verl の評価フレームワークに基づいた結果のみを報告します。

```
git clone git@github.com:volcengine/verl.git
cd verl
python3 -m uv pip install -e ".[sglang]"

export WANDB_API_KEY=<YOUR_WANDB_API_KEY>

python3 examples/data_preprocess/math_dataset.py --local_dir ~/data/math
huggingface-cli download Qwen/Qwen2.5-7B-Instruct --local-dir $HOME/models/Qwen2.5-7B-Instruct

export CUDA_VISIBLE_DEVICES=0,1,2,3
bash recipe/sppo/run_qwen2.5-7b_rm.sh
```

インストール時に flash-attn のインストールが失敗することがあります。その場合は、以下のコマンドを実行して手動でインストールできます。

```bash
python3 -m uv pip install wheel
python3 -m uv pip install packaging
python3 -m uv pip install flash-attn --no-build-isolation --no-deps
```

## 謝辞

以下の貢献者からのご協力とご指導に心より感謝申し上げます。

- [Yue Wu](https://yuewu.us/)
- [Chendong Wang](https://cdwang96.github.io/)
- [Yifan Zhang](https://github.com/yifanzhang-pro)
- [Yongan Xiang](https://github.com/BearBiscuit05)
- [Junrong Lin](https://github.com/ocss884)
- [Yuxuan Tong](https://github.com/tongyx361)
- [Guangming Shen](https://github.com/PeterSH6)
- [Biao He](https://www.linkedin.com/in/biao-he/)
- [Qingquan Song](https://qingquansong.github.io/)
- [Quanquan Gu](https://web.cs.ucla.edu/~qgu/)