"""
Variational Autoencoder (VAE) Implementations
Includes: Basic VAE, Beta-VAE, and Conditional VAE (CVAE)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Tuple, Optional


class VAE(nn.Module):
    """
    Basic Variational Autoencoder for music feature extraction
    """
    def __init__(self, input_dim: int, latent_dim: int = 32, hidden_dims: list = None):
        super(VAE, self).__init__()
        
        if hidden_dims is None:
            hidden_dims = [256, 128, 64]
        
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        
        # Encoder
        encoder_layers = []
        prev_dim = input_dim
        for h_dim in hidden_dims:
            encoder_layers.extend([
                nn.Linear(prev_dim, h_dim),
                nn.ReLU(),
                nn.BatchNorm1d(h_dim),
                nn.Dropout(0.2)
            ])
            prev_dim = h_dim
        
        self.encoder = nn.Sequential(*encoder_layers)
        
        # Latent space parameters
        self.fc_mu = nn.Linear(hidden_dims[-1], latent_dim)
        self.fc_logvar = nn.Linear(hidden_dims[-1], latent_dim)
        
        # Decoder
        decoder_layers = []
        prev_dim = latent_dim
        for h_dim in reversed(hidden_dims):
            decoder_layers.extend([
                nn.Linear(prev_dim, h_dim),
                nn.ReLU(),
                nn.BatchNorm1d(h_dim),
                nn.Dropout(0.2)
            ])
            prev_dim = h_dim
        
        decoder_layers.append(nn.Linear(hidden_dims[0], input_dim))
        self.decoder = nn.Sequential(*decoder_layers)
    
    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode input to latent parameters"""
        h = self.encoder(x)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar
    
    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """Reparameterization trick"""
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std
    
    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Decode latent vector to reconstruction"""
        return self.decoder(z)
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass through VAE"""
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z)
        return recon, mu, logvar
    
    def loss_function(self, recon: torch.Tensor, x: torch.Tensor, 
                     mu: torch.Tensor, logvar: torch.Tensor, 
                     beta: float = 1.0) -> Tuple[torch.Tensor, dict]:
        """
        VAE loss = Reconstruction loss + beta * KL divergence
        beta=1.0 for standard VAE, beta>1 for Beta-VAE
        """
        # Reconstruction loss (MSE)
        recon_loss = F.mse_loss(recon, x, reduction='sum')
        
        # KL divergence
        kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
        
        # Total loss
        loss = recon_loss + beta * kl_loss
        
        return loss, {
            'total_loss': loss.item(),
            'recon_loss': recon_loss.item(),
            'kl_loss': kl_loss.item()
        }


class ConvVAE(nn.Module):
    """
    Convolutional VAE for spectrogram or MFCC features
    Input shape: (batch, channels, height, width)
    """
    def __init__(self, input_channels: int = 1, latent_dim: int = 32, 
                 input_height: int = 128, input_width: int = 128):
        super(ConvVAE, self).__init__()
        
        self.latent_dim = latent_dim
        self.input_channels = input_channels
        
        # Encoder
        self.encoder = nn.Sequential(
            # Layer 1: (1, 128, 128) -> (32, 64, 64)
            nn.Conv2d(input_channels, 32, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.BatchNorm2d(32),
            
            # Layer 2: (32, 64, 64) -> (64, 32, 32)
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.BatchNorm2d(64),
            
            # Layer 3: (64, 32, 32) -> (128, 16, 16)
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.BatchNorm2d(128),
            
            # Layer 4: (128, 16, 16) -> (256, 8, 8)
            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.BatchNorm2d(256),
        )
        
        # Calculate flattened dimension
        self.flatten_dim = 256 * (input_height // 16) * (input_width // 16)
        
        # Latent space
        self.fc_mu = nn.Linear(self.flatten_dim, latent_dim)
        self.fc_logvar = nn.Linear(self.flatten_dim, latent_dim)
        self.fc_decode = nn.Linear(latent_dim, self.flatten_dim)
        
        # Decoder
        self.decoder = nn.Sequential(
            # Layer 1: (256, 8, 8) -> (128, 16, 16)
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.BatchNorm2d(128),
            
            # Layer 2: (128, 16, 16) -> (64, 32, 32)
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.BatchNorm2d(64),
            
            # Layer 3: (64, 32, 32) -> (32, 64, 64)
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.BatchNorm2d(32),
            
            # Layer 4: (32, 64, 64) -> (1, 128, 128)
            nn.ConvTranspose2d(32, input_channels, kernel_size=4, stride=2, padding=1),
            nn.Sigmoid()
        )
        
        self.height = input_height // 16
        self.width = input_width // 16
    
    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode input to latent parameters"""
        h = self.encoder(x)
        h = h.view(h.size(0), -1)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar
    
    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """Reparameterization trick"""
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std
    
    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Decode latent vector to reconstruction"""
        h = self.fc_decode(z)
        h = h.view(h.size(0), 256, self.height, self.width)
        return self.decoder(h)
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass through ConvVAE"""
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z)
        return recon, mu, logvar
    
    def loss_function(self, recon: torch.Tensor, x: torch.Tensor, 
                     mu: torch.Tensor, logvar: torch.Tensor, 
                     beta: float = 1.0) -> Tuple[torch.Tensor, dict]:
        """VAE loss function"""
        # Reconstruction loss
        recon_loss = F.mse_loss(recon, x, reduction='sum')
        
        # KL divergence
        kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
        
        # Total loss
        loss = recon_loss + beta * kl_loss
        
        return loss, {
            'total_loss': loss.item(),
            'recon_loss': recon_loss.item(),
            'kl_loss': kl_loss.item()
        }


class BetaVAE(VAE):
    """
    Beta-VAE for disentangled representations
    Simply uses VAE with beta > 1.0
    """
    def __init__(self, input_dim: int, latent_dim: int = 32, 
                 hidden_dims: list = None, beta: float = 4.0):
        super(BetaVAE, self).__init__(input_dim, latent_dim, hidden_dims)
        self.beta = beta
    
    def compute_loss(self, recon: torch.Tensor, x: torch.Tensor, 
                    mu: torch.Tensor, logvar: torch.Tensor) -> Tuple[torch.Tensor, dict]:
        """Compute loss with beta weighting"""
        return self.loss_function(recon, x, mu, logvar, beta=self.beta)


class ConditionalVAE(nn.Module):
    """
    Conditional VAE (CVAE) for conditioned generation
    Conditions on labels (e.g., genre, language)
    """
    def __init__(self, input_dim: int, latent_dim: int = 32, 
                 num_classes: int = 10, hidden_dims: list = None):
        super(ConditionalVAE, self).__init__()
        
        if hidden_dims is None:
            hidden_dims = [256, 128, 64]
        
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.num_classes = num_classes
        
        # Encoder (input + one-hot label)
        encoder_layers = []
        prev_dim = input_dim + num_classes
        for h_dim in hidden_dims:
            encoder_layers.extend([
                nn.Linear(prev_dim, h_dim),
                nn.ReLU(),
                nn.BatchNorm1d(h_dim),
                nn.Dropout(0.2)
            ])
            prev_dim = h_dim
        
        self.encoder = nn.Sequential(*encoder_layers)
        
        # Latent space
        self.fc_mu = nn.Linear(hidden_dims[-1], latent_dim)
        self.fc_logvar = nn.Linear(hidden_dims[-1], latent_dim)
        
        # Decoder (latent + one-hot label)
        decoder_layers = []
        prev_dim = latent_dim + num_classes
        for h_dim in reversed(hidden_dims):
            decoder_layers.extend([
                nn.Linear(prev_dim, h_dim),
                nn.ReLU(),
                nn.BatchNorm1d(h_dim),
                nn.Dropout(0.2)
            ])
            prev_dim = h_dim
        
        decoder_layers.append(nn.Linear(hidden_dims[0], input_dim))
        self.decoder = nn.Sequential(*decoder_layers)
    
    def encode(self, x: torch.Tensor, c: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode input conditioned on label"""
        inputs = torch.cat([x, c], dim=1)
        h = self.encoder(inputs)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar
    
    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """Reparameterization trick"""
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std
    
    def decode(self, z: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        """Decode latent vector conditioned on label"""
        inputs = torch.cat([z, c], dim=1)
        return self.decoder(inputs)
    
    def forward(self, x: torch.Tensor, c: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass through CVAE"""
        mu, logvar = self.encode(x, c)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z, c)
        return recon, mu, logvar
    
    def loss_function(self, recon: torch.Tensor, x: torch.Tensor, 
                     mu: torch.Tensor, logvar: torch.Tensor, 
                     beta: float = 1.0) -> Tuple[torch.Tensor, dict]:
        """CVAE loss function"""
        # Reconstruction loss
        recon_loss = F.mse_loss(recon, x, reduction='sum')
        
        # KL divergence
        kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
        
        # Total loss
        loss = recon_loss + beta * kl_loss
        
        return loss, {
            'total_loss': loss.item(),
            'recon_loss': recon_loss.item(),
            'kl_loss': kl_loss.item()
        }


def train_vae(model: nn.Module, train_loader, optimizer, device, beta: float = 1.0, 
              conditional: bool = False) -> dict:
    """
    Train VAE for one epoch
    """
    model.train()
    total_loss = 0
    total_recon = 0
    total_kl = 0
    
    for batch_idx, data in enumerate(train_loader):
        if conditional:
            # Handle different data formats
            if isinstance(data, (tuple, list)):
                if len(data) >= 2:
                    x, labels = data[0], data[1]
                else:
                    raise ValueError("Conditional VAE requires labels in dataset")
            else:
                raise ValueError("Conditional VAE requires labels in dataset")
            
            x = x.to(device)
            labels = labels.to(device)
            
            # One-hot encode labels
            c = F.one_hot(labels, num_classes=model.num_classes).float()
            
            optimizer.zero_grad()
            recon, mu, logvar = model(x, c)
        else:
            x = data[0].to(device) if isinstance(data, (tuple, list)) else data.to(device)
            
            optimizer.zero_grad()
            recon, mu, logvar = model(x)
        
        loss, metrics = model.loss_function(recon, x, mu, logvar, beta)
        loss.backward()
        optimizer.step()
        
        total_loss += metrics['total_loss']
        total_recon += metrics['recon_loss']
        total_kl += metrics['kl_loss']
    
    n_samples = len(train_loader.dataset)
    return {
        'loss': total_loss / n_samples,
        'recon_loss': total_recon / n_samples,
        'kl_loss': total_kl / n_samples
    }


def extract_latent_features(model: nn.Module, data_loader, device, 
                           conditional: bool = False) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """
    Extract latent representations from trained VAE
    """
    model.eval()
    latent_features = []
    labels_list = []
    
    with torch.no_grad():
        for data in data_loader:
            if conditional:
                # Handle different data formats for conditional VAE
                if isinstance(data, (tuple, list)):
                    if len(data) >= 2:
                        x, labels = data[0], data[1]
                    else:
                        raise ValueError("Conditional VAE requires labels in dataset")
                else:
                    raise ValueError("Conditional VAE requires labels in dataset")
                
                x = x.to(device)
                labels = labels.to(device)
                c = F.one_hot(labels, num_classes=model.num_classes).float()
                mu, _ = model.encode(x, c)
                labels_list.append(labels.cpu().numpy())
            else:
                x = data[0].to(device) if isinstance(data, (tuple, list)) else data.to(device)
                mu, _ = model.encode(x)
                if isinstance(data, (tuple, list)) and len(data) > 1:
                    labels_list.append(data[1].numpy())
            
            latent_features.append(mu.cpu().numpy())
    
    latent_features = np.vstack(latent_features)
    labels_array = np.hstack(labels_list) if labels_list else None
    
    return latent_features, labels_array
