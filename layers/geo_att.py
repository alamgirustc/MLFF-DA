import torch
import torch.nn as nn

class GeoAttention(nn.Module):
    def __init__(self, embed_dim):
        super(GeoAttention, self).__init__()
        self.embed_dim = embed_dim
        # You can add additional layers or transformations here if needed

    def forward(self, att_feats, geo_feats):
        # Assuming att_feats and geo_feats_transformed have the same dimensions
        # Apply element-wise multiplication to integrate both features
        integrated_features = att_feats * geo_feats
        integrated_features = integrated_features + att_feats 

        return integrated_features
