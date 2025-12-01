# レシピ: エントロピー機構 (Entropy Mechanism)

最終更新日: 06/27/2025.


<div align="center">

  大規模言語モデルの推論のための強化学習におけるエントロピー機構。

[![Paper](https://img.shields.io/badge/paper-A42C25?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/pdf/2505.22617)  [![Github](https://img.shields.io/badge/PRIME-000000?style=for-the-badge&logo=github&logoColor=000&logoColor=white)](https://github.com/PRIME-RL/Entropy-Mechanism-of-RL) [![alphaXiv](https://img.shields.io/badge/discussion-A42C25?style=for-the-badge&logo=arxiv&logoColor=white&color=blue
)](https://www.alphaxiv.org/abs/2505.22617) [![Twitter](https://img.shields.io/badge/Twitter-%23000000.svg?style=for-the-badge&logo=twitter&logoColor=white)](https://x.com/stingning/status/1928088554166505667) [![Twitter](https://img.shields.io/badge/Twitter-%23000000.svg?style=for-the-badge&logo=twitter&logoColor=white)](https://x.com/charlesfornlp/status/1928089451080585283) [![Twitter-ak](https://img.shields.io/badge/Twitter-%23000000.svg?style=for-the-badge&logo=twitter&logoColor=white)](https://x.com/_akhaliq/status/1928077929105268861)


<div align="center" style="font-family: Arial, sans-serif;">
  <p>
    <a href="#🎉news" style="text-decoration: none; font-weight: bold;">🎉 ニュース</a> •
    <a href="#✨getting-started" style="text-decoration: none; font-weight: bold;">✨ 導入</a> •
    <a href="#📖introduction" style="text-decoration: none; font-weight: bold;">📖 はじめに</a>
  </p>
  <p>
    <a href="#🎈citation" style="text-decoration: none; font-weight: bold;">🎈 引用</a> •
    <a href="#🌻acknowledgement" style="text-decoration: none; font-weight: bold;">🌻 謝辞</a> •
    <a href="#📬Contact" style="text-decoration: none; font-weight: bold;">📬 連絡先</a> •
    <a href="#📈star-history" style="text-decoration: none; font-weight: bold;">📈 スター履歴</a>
  </p>
</div>

</div>


## 🎉News

- **[2025/05/29]** 🎉 Huggingface Daily Papersで**デイリー1位**を獲得しました [Huggingface Daily Papers](https://huggingface.co/papers?date=2025-05-29).
- **[2025/05/29]** arXivで論文を公開しました。 [こちら](https://arxiv.org/pdf/2505.22617)をご覧ください。LLMの強化学習におけるエントロピー機構に関する考察と、エントロピーの崩壊を緩和するための2つのシンプルかつ効果的な戦略を提案しています。



## ✨Getting started

学習データの準備ができた後、Qwen2.5-7Bをシングルノードで学習させる場合、KL-Covアプローチを例にとると、以下のように実行するだけです。

```
cd verl
conda activate your_env
bash recipe/dapo/7b_kl_cov.sh
```

一方、Qwen2.5-32Bをマルチノードで学習させる場合、次のコマンドを実行できます。

```
cd verl
conda activate your_env
bash recipe/dapo/32b_kl_cov.sh
```

## 📖Introduction

<div align="left">
  <img src="https://github.com/PRIME-RL/Entropy-Mechanism-of-RL/blob/main/figures/e2a.jpg?raw=true" alt="issue" style="width: 96%; height: auto;">
</div>

本論文は、大規模言語モデル (LLM) の推論に対する強化学習 (RL) をスケーリングする際の**エントロピー崩壊**の問題に対処します。この問題では、学習中にポリシーのエントロピーが急激に低下し、過信とパフォーマンスの飽和につながります。我々は、エントロピー ($H$) とパフォーマンス ($R$) の間に $R=−aexp(H)+b$ という関係を経験的に確立し、パフォーマンスがエントロピーの枯渇によってボトルネックになっていることを示します。

<div align="left">
  <img src="https://github.com/PRIME-RL/Entropy-Mechanism-of-RL/blob/main/figures/cov.jpg?raw=true" alt="issue" style="width: 96%; height: auto;">
</div>

理論的には、エントロピーの変化は、行動確率とロジット更新の間の**共分散 (covariance)** によって引き起こされることを見出しました。これは、ポリシー勾配法におけるアドバンテージと相関します。高確率で高アドバンテージな行動はエントロピーを減少させ、低頻度だが高アドバンテージな行動はエントロピーを増加させます。経験的には、共分散項は正のままであり、これがエントロピーの単調な減少を説明します。これを緩和するために、高共分散トークンに対する更新を制限する $\text{Clip-Cov}$ と $\text{KL-Cov}$ を提案します。これらの手法はエントロピーの崩壊を効果的に防ぎ、パフォーマンスを向上させます。

## 📃Evaluation

<div align="left">
  <img src="https://github.com/PRIME-RL/Entropy-Mechanism-of-RL/blob/main/figures/performance_fig.jpg?raw=true" alt="issue" style="width: 96%; height: auto;">
</div>


我々の手法は、学習全体を通して、著しく高いレベルのエントロピーを維持することができます。例えば、ベースラインのエントロピーがプラトーに達し、もはや消費されなくなった場合でも、$\text{KL-Cov}$ 手法は10倍以上のエントロピーレベルを維持します。同時に、ポリシーモデルの応答長は着実に増加し、テストセットでのパフォーマンスはベースラインのパフォーマンスを一貫して上回ります。これは、我々のモデルが学習中に**より自由に探索**し、RLを通じてより良いポリシーを獲得できていることを示唆しています。
| **手法**        | **AIME24** | **AIME25** |  **AMC** | **MATH-500** | **OMNI-MATH** | **OlympiadBench** | **Minerva** | **平均** |
| ----------------- | ---------: | ---------: | -------: | -----------: | ------------: | ----------------: | ----------: | -------: |
| *Qwen2.5-7B*      |            |            |          |              |               |                   |             |          |
| GRPO              |       21.2 |       9.6 |     58.7 |         78.8 |          27.9 |              40.7 |        36.7 |     38.6 |
| w. Clip-higher    |       18.1 |      11.5 |     56.6 |         79.2 |          29.8 |              43.3 |        40.4 |     38.8 |
| w. **`CLIP-Cov`** |       22.1 |   **15.8** |     58.2 |         80.4 |      **30.5** |          **44.1** |    **41.1** |     40.4 |
| w. **`KL-Cov`**   |   **22.6** |      12.9 | **61.4** |     **80.8** |          29.1 |              42.6 |        38.2 | **40.6** |
| *Qwen2.5-32B*     |            |            |          |              |               |                   |             |          |
| GRPO              |       21.8 |      16.2 |     69.7 |         84.2 |          35.2 |              43.6 |        45.5 |     45.8 |
| w. Clip-higher    |       35.6 |      22.3 |     69.5 |         77.2 |          35.1 |              42.5 |        43.0 |     47.2 |
| w. **`CLIP-Cov`** |       32.3 |      22.7 |     67.2 |     **87.0** |      **42.0** |          **57.2** |        46.0 |     50.3 |
| w. **`KL-Cov`**   |   **36.8** |   **30.8** | **74.5** |         84.6 |          39.1 |              49.0 |    **46.3** | **52.2** |

我々の2つのアプローチはどちらも、すべてのベンチマークで非自明な改善を達成しています。GRPOと比較して、我々の手法は7Bモデルで平均2.0%、32Bモデルで6.4%上回ります。さらに、我々の手法はより大規模なQwen2.5-32Bでより大きな改善をもたらすことを観察しました。具体的には、最も挑戦的なベンチマークであるAIME24およびAIME25において、我々の手法はGRPOと比較してそれぞれ15.0%および14.6%の改善を達成しました。


## 🎈Citation
もし本論文やリポジトリが役立つと感じた場合は、以下の情報を引用してください。

```bibtex
@article{cui2025entropy,
  title={The Entropy Mechanism of Reinforcement Learning for Reasoning Language Models},
  author={Cui, Ganqu and Zhang, Yuchen and Chen, Jiacheng and Yuan, Lifan and Wang, Zhi and Zuo, Yuxin and Li, Haozhan and Fan, Yuchen and Chen, Huayu and Chen, Weize and others},
  journal={arXiv preprint arXiv:2505.22617},
  year={2025}
}
```
## 🌻Acknowledgement
我々の強化学習アルゴリズムは [verl](https://github.com/volcengine/verl) を拡張して実装しました。推論には [vLLM](https://github.com/vllm-project/vllm) を利用しています。モデルは主に [Qwen2.5 ファミリー](https://github.com/QwenLM/Qwen2.5) で学習されました。学習データは [DAPO-MATH](https://huggingface.co/datasets/BytedTsinghua-SIA/DAPO-Math-17k) から構築されました。彼らの素晴らしい貢献に感謝いたします！

## 📬 Contact

質問、議論、または共同研究の機会については、お気軽にお問い合わせください:
- Ganqu Cui: cuiganqu@pjlab.org.cn
- Yuchen Zhang: yuchen.zhang2003@gmail.com
- Jiacheng Chen: jackchan9345@gmail.com
- Ning Ding: ningding.cs@gmail.com