
import torch
import torch.nn as nn

class MAE(nn.Module):
    def __init__(self, encoder, decoder):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder

    def forward(self, x):
        latent = self.encoder(x)
        recon = self.decoder(latent)
        return recon
