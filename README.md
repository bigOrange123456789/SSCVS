<h1 align="center">
  🩻 Self-Supervised X-Ray Coronary Angiography Segmentation with Vessel-Aware Synthesis Learning
</h1>

<p align="center"><strong>📰 IEEE Journal of Biomedical and Health Informatics (JBHI), 2026 · Research code</strong></p>

<p align="center">
  <a href="https://ieeexplore.ieee.org/document/11488688"><img src="https://img.shields.io/badge/Paper-IEEE%20JBHI%202026-blue" alt="Paper"></a>
  <a href="https://doi.org/10.1109/JBHI.2026.3685986"><img src="https://img.shields.io/badge/DOI-10.1109%2FJBHI.2026.3685986-lightgrey" alt="DOI"></a>
  <img src="https://img.shields.io/badge/Learning-Self--Supervised-orange" alt="Self-supervised">
  <img src="https://img.shields.io/badge/Follow--up-PIAD%20(AAAI%202027)-purple" alt="Follow-up: PIAD">
</p>

<p align="center">
  Shuang Liang<sup>1</sup> · Zhicheng Liu<sup>1</sup> · Guangyuan Liu<sup>1</sup> ·
  Tianliang Yao<sup>2</sup> · Chunyi Yang<sup>1</sup> · Peng Qi<sup>2,3,*</sup>
</p>

<p align="center">
  <a href="#-overview">🔍 Overview</a> ·
  <a href="#-downloads">📦 Downloads</a> ·
  <a href="#-usage">🚀 Usage</a> ·
  <a href="#-contact">📬 Contact</a> ·
  <a href="#-cite-sscvs">📜 Cite SSCVS</a> ·
  <a href="#-follow-up-work">🔭 Follow-up work</a> ·
  <a href="#-related-publications-in-this-series">📚 Related papers</a>
</p>

<details>
<summary>🏛️ Author affiliations</summary>

1. School of Computer Science and Technology, Tongji University, Shanghai 200092, China.
2. Department of Control Science and Engineering, College of Electronic and Information Engineering, and Shanghai Institute of Intelligent Science and Technology, Tongji University, Shanghai 200092, China.
3. State Key Laboratory of Cardiovascular Diseases and Medical Innovation Center, Shanghai East Hospital, School of Medicine, Tongji University, Shanghai 200092, China.

<sup>*</sup> Corresponding author: Peng Qi.

</details>

## 🔍 Overview

**SSCVS** is a self-supervised method for vessel segmentation in X-ray coronary angiography (XCA) images. It synthesizes realistic vessel-like structures and learns from them together with unlabeled angiograms through **vessel-aware synthesis learning**. No manual annotations are needed.

## 📦 Downloads

| Resource | Download | Access code |
| --- | --- | :---: |
| 🧩 Trained models | [Xunlei Drive](https://pan.xunlei.com/s/VOrR3FfC61LLMqoTIomfFAPFA1?pwd=r9s8) | `r9s8` |
| 🖼️ Training data | [Xunlei Drive](https://pan.xunlei.com/s/VOrR5RAQcjOPSwjwyLkGDVErA1?pwd=vb8g) | `vb8g` |
| 🗂️ Historical code (ablation and additional evaluation) | [Xunlei Drive](https://pan.xunlei.com/s/VOrQycW9Xuiq3U095r3LBFg3A1?pwd=k5w3) | `k5w3` |

<!-- Put the weights in the "logs/" directory. -->

## 🚀 Usage

### 🧬 1. Generate synthetic vessel images

```bash
python Data/XCAD/make_fakevessel12.py
```

### 🏋️ 2. Train the model

```bash
python train.py
```

<!-- python train_DA_contrast_liot_finalversion.py -->

### 📊 3. Evaluate the results

```bash
python evaluate.py
```

<!-- python test.py -->

## 📬 Contact

If you are interested in our work, please feel free to contact us:

- 📧 [2814255951@qq.com](mailto:2814255951@qq.com)
- 📧 [2411497@tongji.edu.cn](mailto:2411497@tongji.edu.cn)
- 📧 [tlyao@link.cuhk.edu.hk](mailto:tlyao@link.cuhk.edu.hk)

## 📜 Cite SSCVS

If you use SSCVS in your research, please cite our paper.

```bibtex
@article{liang2026sscvs,
  author    = {Liang, Shuang and Liu, Zhicheng and Liu, Guangyuan and
               Yao, Tianliang and Yang, Chunyi and Qi, Peng},
  title     = {Self-Supervised {X-Ray} Coronary Angiography Segmentation with
               Vessel-Aware Synthesis Learning},
  journal   = {IEEE Journal of Biomedical and Health Informatics},
  year      = {2026},
  pages     = {1--11},
  doi       = {10.1109/JBHI.2026.3685986},
  note      = {Early access}
}
```

## 🔭 Follow-up work

### 🫀 Motion-semantic decomposition of XCA videos

[PIAD: Prior-Internalized Adaptive Decomposition of Motion-Semantic Layers in X-ray Coronary Angiography Videos](#)  
🎉 *AAAI 2027 · Main Technical Track*

PIAD builds on SSCVS and extends it from XCA images to XCA videos. It splits video dynamics into rigid, soft, and fluid layers, which leads to cleaner vessel representations. SSCVS serves as one of its downstream segmentation models.

<details>
<summary>📋 BibTeX</summary>

```bibtex
@inproceedings{liang2027piad,
  author    = {Liang, Shuang and Liu, Zhicheng and Yang, Chunyi and
               Yao, Tianliang and Wang, Yu and Qi, Peng},
  title     = {{PIAD}: Prior-Internalized Adaptive Decomposition of Motion-Semantic
               Layers in {X-ray} Coronary Angiography Videos},
  booktitle = {Proceedings of the {AAAI} Conference on Artificial Intelligence},
  year      = {2027}
}
```

</details>

## 📚 Related publications in this series

### 🤖 Image-guided robotic catheterization

[Hierarchical Learning Framework for Task-Level Autonomous Intraoperative Image-Guided Robotic Catheterization With In Vivo Validation](https://doi.org/10.1109/TRO.2026.3747246)  
📰 *IEEE Transactions on Robotics*

<details>
<summary>📋 BibTeX</summary>

```bibtex
@article{yao2026catheterization,
  author    = {Yao, Tianliang and Liu, Dong and Liu, Tao and
               Lu, Bo and Yuan, Yixuan and Seneviratne, Lakmal and
               Althoefer, Kaspar and Dai, Jian S. and Qi, Peng},
  title     = {Hierarchical Learning Framework for Task-Level Autonomous
               Intraoperative Image-Guided Robotic Catheterization With In Vivo
               Validation},
  journal   = {IEEE Transactions on Robotics},
  year      = {2026},
  volume    = {42},
  pages     = {4320--4339},
  doi       = {10.1109/TRO.2026.3747246}
}
```

</details>

### 🧠 Embodied intelligence in endovascular robotics

[Advancing Embodied Intelligence in Robotic-Assisted Endovascular Procedures: A Systematic Review of AI Solutions](https://doi.org/10.1109/RBME.2025.3641383)  
📰 *IEEE Reviews in Biomedical Engineering*

<details>
<summary>📋 BibTeX</summary>

```bibtex
@article{yao2026embodied,
  author    = {Yao, Tianliang and Lu, Bo and Kowarschik, Markus and
               Yuan, Yixuan and Zhao, Hubin and Ourselin, Sebastien and
               Althoefer, Kaspar and Ge, Junbo and Qi, Peng},
  title     = {Advancing Embodied Intelligence in Robotic-Assisted Endovascular
               Procedures: A Systematic Review of {AI} Solutions},
  journal   = {IEEE Reviews in Biomedical Engineering},
  year      = {2026},
  volume    = {19},
  pages     = {248--266},
  doi       = {10.1109/RBME.2025.3641383}
}
```

</details>
