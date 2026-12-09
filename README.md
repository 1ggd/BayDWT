# BayDWT: Uncertainty-Aware Frequency Decomposition for Generalizable Tree Crown Segmentation

Tree crown segmentation (TCS) in optical remote sensing faces compound domain shift caused by sensor radiometric drift and geographic and climatic variations. **BayDWT** is an uncertainty-aware network that combines Bayesian manifold transformation, wavelet-based asymmetric style enhancement, and uncertainty-aware attention. It performs diverse style perturbations in the frequency domain and uses uncertainty to control data augmentation and boundary attention, thereby learning domain-invariant features effectively.

## Overview

![BayDWT teaser](figures/teaser.png)

*Limitations of mainstream methods for domain shift (left) and comparison with BayDWT (right).*

## Architecture

![BayDWT architecture](figures/architecture.png)

*Overall architecture of BayDWT, including Asymmetric Wavelet-Style Enhancement (AWSE), Domain-Invariant Bayesian Representation (DIBR), and Uncertainty-Topk Attention (UTA).*
