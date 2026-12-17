"""NN model implementations.

Each sub-module defines one or more model architectures that are registered
in ``nn/api.py:AVAILABLE_NNS``.

Sub-modules:
    Attention  — Transformer building blocks (mod_transformer, SampleWiseTranformer, ...)
    CNN        — Convolutional blocks (TCN, ResNet-1D, ResNet-2D)
    RNN        — RNN-based models (gru, lstm, rnn_general, etc.)
    PatchTST   — Patch-based Time Series Transformer
    TSMixer    — Time-Series MLP-Mixer
    ModernTCN  — Modern Temporal Convolutional Network
    TRA        — Temporal Routing Adaptor (multi-state)
    FactorVAE  — VAE-based factor model
    PLE        — Progressive Layered Extraction multi-task GRU
    MoE        — Mixture-of-Experts GRU with market-aware expert
    master     — Market-guided stock Transformer
    RiskAttGRU — GRU with risk-factor cross-attention
    TFT        — Temporal Fusion Transformer
    gnn        — Alpha-Beta Co-Mining GRU (Astgnn)
    astgnn_base — Five-day GRU with optional industry/size return components
    stock_jepa — Daily latent path prediction with optional ridge anchors
    stock_jepa_rank — Joint ten-day embedding prediction and long-only ranking
    stock_jepa_full — Point-in-time market and stock descriptors with a frozen readout stage
    ResNetGru  — ResNet-GRU
    TransformerGru — Intra-day Transformer + day GRU
    ResNetTransformer — ResNet bar encoder + day Transformer
    ResNetMlp  — ResNet bar encoder + temporal MLP
"""
from . import (
    CNN, TFT , ModernTCN , PatchTST , PLE , RNN , RiskAttGRU , MoE ,
    TSMixer , TRA , FactorVAE , master ,
    Attention , gnn , astgnn_base , stock_jepa , stock_jepa_full , stock_jepa_rank , resnet_gru ,
    transformer_gru , resnet_transformer , resnet_mlp ,
)
