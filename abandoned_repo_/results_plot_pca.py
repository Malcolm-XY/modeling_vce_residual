# -*- coding: utf-8 -*-
"""
Created on Thu Oct 30 13:50:52 2025

@author: usouu
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE


def draw_tsne(cis_dict):
    models = list(cis_dict.keys())
    data = np.vstack([cis_dict[m] for m in models])  # shape: (n_models, n_channels)
    
    # ====== t-SNE 降维 ======
    tsne = TSNE(n_components=2, perplexity=2, random_state=42, n_iter=2000)
    tsne_result = tsne.fit_transform(data)

    # ====== 绘图 ======
    fig, axes = plt.subplots(figsize=(7, 6))
    
    # --- t-SNE ---
    axes.scatter(tsne_result[:, 0], tsne_result[:, 1], s=80)
    for i, m in enumerate(models):
        axes.text(tsne_result[i, 0] + 0.01, tsne_result[i, 1], m, fontsize=10)
    axes.set_title('t-SNE Projection (2D)')
    axes.set_xlabel('Dim 1')
    axes.set_ylabel('Dim 2')
    axes.grid(True, linestyle='--', alpha=0.3)
    
    plt.tight_layout()
    plt.show()