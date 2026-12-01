import torch  
import torch.nn as nn  
import torch.nn.functional as F
import numpy as np  
from pyriemann.utils.mean import mean_riemann
from pyriemann.utils.distance import distance_riemann
import copy
from models.base_model import BaseVAE
from utils.spd_utils import ensure_spd
import gc
import scipy
import torch.linalg
import itertools

HIDDEN_DIM   = 64
D_HIDDEN_DIM = 64

class _Encoder(nn.Module):
    def __init__(self, input_dim: int, latent_dim: int):
        super().__init__()
        hd = HIDDEN_DIM
        self.norm = nn.LayerNorm(input_dim)
        self.net  = nn.Sequential(
            nn.Linear(input_dim, hd), nn.ELU(),
            nn.Linear(hd, hd),        nn.ELU(),
        )
        self.mu_head = nn.Linear(hd, latent_dim)
        self.lv_head = nn.Linear(hd, latent_dim)

    def forward(self, x):
        h = self.net(self.norm(x))
        return self.mu_head(h), self.lv_head(h)


class _Decoder(nn.Module):
    def __init__(self, input_dim: int, latent_dim: int):
        super().__init__()
        hd = HIDDEN_DIM
        self.net = nn.Sequential(
            nn.Linear(latent_dim, hd), nn.ELU(),
            nn.Linear(hd, hd),          nn.ELU(),
            nn.Linear(hd, input_dim),
        )

    def forward(self, z):
        return self.net(z)

class Discriminator(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        hd = D_HIDDEN_DIM
        self.net = nn.Sequential(
            #nn.LayerNorm(input_dim), # rescales every input vector, so discriminator cannot see a sample's overall scale or offset
            nn.Linear(input_dim, hd), nn.ELU(),
            nn.Linear(hd, hd // 2),   nn.ELU(),
            nn.Linear(hd // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)

class SGAN(BaseVAE):

    def __init__(self, n_channels, latent_dim, seed=11):
        super().__init__(n_channels, latent_dim, seed)
        
        torch.manual_seed(seed)
        self.spd_dim = (n_channels * (n_channels + 1)) // 2
        
        if n_channels <= 5:
            self.epsilon = 1e-6
        else:
            self.epsilon = 1e-5  # increased value for larger matrices
            print(f"Using {self.epsilon} as epsilon")
        
        # store reference point for the manifold
        self.reference = None
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        # encoder networkwait
        self.encoder = _Encoder(self.spd_dim, latent_dim)
        self.decoder = _Decoder(self.spd_dim, latent_dim)
        self.discriminator = Discriminator(self.spd_dim)

        self.init_weights()

    def _matrix_sqrt_pytorch(self, matrix_batch): # expects a batch of tensors
        """Computes batch-wise matrix square root: M = V @ diag(sqrt(L)) @ V.T"""
        matrix_batch_sym = (matrix_batch + matrix_batch.transpose(-2, -1)) / 2.0
        L, Q = torch.linalg.eigh(matrix_batch_sym)
        # clamp eigenvalues to be non-negative before sqrt
        L_clamped_for_sqrt = torch.clamp(L, min=0.0)
        L_sqrt = torch.sqrt(L_clamped_for_sqrt)
        return Q @ torch.diag_embed(L_sqrt) @ Q.transpose(-2, -1)

    def _matrix_inv_sqrt_pytorch(self, matrix_batch):
        """Computes batch-wise inverse matrix square root: M = V @ diag(1/sqrt(L)) @ V.T"""
        matrix_batch_sym = (matrix_batch + matrix_batch.transpose(-2, -1)) / 2.0
        L, Q = torch.linalg.eigh(matrix_batch_sym)
        L_inv_sqrt = L.pow(-0.5)
        return Q @ torch.diag_embed(L_inv_sqrt) @ Q.transpose(-2, -1)

    def _matrix_exp_pytorch(self, matrix_batch, max_abs_eig_clip=20.0):
        """Computes batch-wise matrix exponential: expm(M) = V @ diag(exp(L)) @ V.T"""
        matrix_batch_sym = (matrix_batch + matrix_batch.transpose(-2, -1)) / 2.0
        L, Q = torch.linalg.eigh(matrix_batch_sym)
        
        if max_abs_eig_clip is not None:
            max_abs_L_per_matrix = torch.max(torch.abs(L), dim=-1, keepdim=True)[0]
            scale_factor = torch.ones_like(max_abs_L_per_matrix)
            condition_to_clip = max_abs_L_per_matrix > max_abs_eig_clip
            # Avoid division by zero if max_abs_L_per_matrix is zero
            safe_max_abs_L = torch.where(condition_to_clip, 
                                        max_abs_L_per_matrix, 
                                        torch.ones_like(max_abs_L_per_matrix))
            scale_factor = torch.where(condition_to_clip, 
                                       max_abs_eig_clip / safe_max_abs_L, 
                                       scale_factor)
            L_scaled = L * scale_factor
        else:
            L_scaled = L
            
        exp_L = torch.exp(L_scaled)
        return Q @ torch.diag_embed(exp_L) @ Q.transpose(-2, -1)

    def _ensure_spd_pytorch(self, matrix_batch):
        """Ensures matrices in the batch are SPD by adding (epsilon - min_eig) * I"""
        matrix_batch_sym = (matrix_batch + matrix_batch.transpose(-2, -1)) / 2.0

        L_batch = torch.linalg.eigvalsh(matrix_batch_sym)
        min_L_batch = torch.min(L_batch, dim=-1, keepdim=True)[0]
        
        additive_factor = torch.clamp(1e-12 - min_L_batch, min=0.0)
        
        identity = torch.eye(matrix_batch_sym.shape[-1], 
                             device=matrix_batch_sym.device, 
                             dtype=matrix_batch_sym.dtype).unsqueeze(0)
                             
        matrix_batch_corrected = matrix_batch_sym + additive_factor.unsqueeze(-1) * identity
        matrix_batch_final = (matrix_batch_corrected + matrix_batch_corrected.transpose(-2, -1)) / 2.0
        return matrix_batch_final

    def set_reference_point(self, X_for_ref_tensor):
        """Compute global reference point as Riemannian mean and store as tensor."""
        # mean_riemann operates on CPU numpy arrays
        X_np_cpu = X_for_ref_tensor.detach().cpu().numpy().astype(np.float64)
        global_mean_np = mean_riemann(X_np_cpu)

        global_mean_np_spd = ensure_spd(global_mean_np, self.epsilon)
        
        self.reference = torch.tensor(global_mean_np_spd, 
                                      device=X_for_ref_tensor.device, 
                                      dtype=X_for_ref_tensor.dtype)
        print(f"Reference point set on device {self.reference.device} with shape {self.reference.shape}")

    def from_tangent_space(self, h): # h is output of decoder -> pytorch tensor
        """Map from tangent space back to SPD manifold"""
        h_mat = self.unvectorize(h) # shape (batch_size, n, n)
        
        if self.reference is None:
            print("Warning: Reference point is None in from_tangent_space. Using Identity as P_ref_sqrt.")
            # P_ref_sqrt will be a batch of identity matrices
            P_ref_sqrt_tensor_b = torch.eye(h_mat.shape[-1], device=h_mat.device, dtype=h_mat.dtype).unsqueeze(0).expand_as(h_mat)
        else:
            # self.reference is (n,n), _matrix_sqrt_pytorch handles single matrix by unsqueezing/squeezing if need
            # or make it explicitly (1,n,n) for broadcasting
            current_ref = self.reference
            if current_ref.ndim == 2: # If it's a single (n,n) matrix
                current_ref = current_ref.unsqueeze(0) # Make it (1,n,n) for batch ops
            P_ref_sqrt_tensor_b = self._matrix_sqrt_pytorch(current_ref)

        # batch operations from here
        tangent_vectors_batch = (h_mat + h_mat.transpose(-2, -1)) / 2.0 # symmetrize
        
        exp_mat_batch = self._matrix_exp_pytorch(tangent_vectors_batch)
        
        # result = P_ref_sqrt @ expm(tangent_vector) @ P_ref_sqrt
        # P_ref_sqrt_tensor_b is (1,n,n) or (batch_size,n,n), exp_mat_batch is (batch_size,n,n)
        result_batch = P_ref_sqrt_tensor_b @ exp_mat_batch @ P_ref_sqrt_tensor_b #
        
        result_batch_spd = self._ensure_spd_pytorch(result_batch) # not needed !!!
        
        # final symmetrization needed for floating point errors
        #result_batch_sym = (result_batch + result_batch.transpose(-2, -1)) / 2.0

        return result_batch_spd

    def to_tangent_space(self, x_batch): # x_batch is input SPD batch -> tensor
        """Map SPD matrices to tangent space"""
        if self.reference is None:
            self.set_reference_point(x_batch)
        
        
        current_ref = self.reference
        if current_ref.ndim == 2: # convert single 2D matrix
            current_ref = current_ref.unsqueeze(0) # make it (1,n,n) for batch ops
        P_ref_inv_sqrt_tensor_b = self._matrix_inv_sqrt_pytorch(current_ref)
        
        x_batch_sym = (x_batch + x_batch.transpose(-2, -1)) / 2.0 # ensure input is symmetric
        
        # whiten: C = P_ref^{-1/2} @ X @ P_ref^{-1/2}
        whitened_batch_intermediate = P_ref_inv_sqrt_tensor_b @ x_batch_sym
        whitened_batch = whitened_batch_intermediate @ P_ref_inv_sqrt_tensor_b
        
        whitened_batch_sym = (whitened_batch + whitened_batch.transpose(-2, -1)) / 2.0 # symmetrize
        
        # matrix logarithm: logm(C) = Q_C @ diag(log(L_C)) @ Q_C^T
        L_w, Q_w = torch.linalg.eigh(whitened_batch_sym)
        log_L_w = torch.log(L_w)
        
        log_whitened_batch = Q_w @ torch.diag_embed(log_L_w) @ Q_w.transpose(-2, -1)
        
        return self.vectorize(log_whitened_batch)   

    def vectorize(self, x):
        """Convert symmetric matrices to vectors (extracts the upper triangular part)"""
        idx = torch.triu_indices(self.n_channels, self.n_channels)
        return x[:, idx[0], idx[1]]
    
    def unvectorize(self, v):
        """Convert vectors back to symmetric matrices"""
        batch_size = v.shape[0]
        matrix = torch.zeros(
            batch_size,
            self.n_channels,
            self.n_channels,
            device=v.device,
            dtype=v.dtype
        )
        idx = torch.triu_indices(self.n_channels, self.n_channels)
        matrix[:, idx[0], idx[1]] = v
        matrix[:, idx[1], idx[0]] = v
        return matrix
    
        
    def encode(self, x):
        """Encode input SPD matrices to latent space"""
        h_tangent = self.to_tangent_space(x)
        mu, logvar = self.encoder(h_tangent)
        return mu, logvar, h_tangent

    def decode(self, z):
        """Decode latent vectors back to SPD matrices"""
        h_decoded = self.decoder(z)
        return self.from_tangent_space(h_decoded), h_decoded
    

    def reparameterize(self, mu, logvar, diversity_scale=2.0):
        """Reparameterization with enforced Hamiltonian dynamics"""

        '''
        if self.training:
            # During training - use mu directly for perfect reconstruction
            return mu
        '''
        std = torch.exp(0.5 * logvar)
        return mu + std * torch.randn_like(std)

    def forward(self, x):
        """Forward pass through the RVAE"""
        # encode input to latent distribution
        mu, logvar, h_encoded_tangent = self.encode(x)
        
        # sample latent vector
        z = self.reparameterize(mu, logvar)

        # decode latent vector
        recon_x, h_decoded_tangent = self.decode(z)
        
        return recon_x, z, mu, logvar, h_encoded_tangent, h_decoded_tangent
    

    def distance_riemann_pytorch(self, A_batch, B_batch, epsilon=1e-7):
        """
        Computes the batch-wise affine-invariant Riemannian distance 
        d_R(A, B) = || logm(A^{-1/2} B A^{-1/2}) ||_F = sqrt(sum(log(eigvals(A^{-1/2} B A^{-1/2}))^2)) using PyTorch!!

        Args:
            A_batch (torch.Tensor): Batch of SPD matrices, shape (batch_size, n, n).
                                    Typically the reference or target matrices.
            B_batch (torch.Tensor): Batch of SPD matrices, shape (batch_size, n, n).
                                    Typically the matrices to compare against the reference.
            epsilon (float): Small value for numerical stability.

        Returns:
            torch.Tensor: Batch of Riemannian distances, shape (batch_size,).
        """
        # ensure matrices are symmetric (numerical precision cause slight asymmetry)
        A_sym = (A_batch + A_batch.transpose(-2, -1)) / 2.0
        B_sym = (B_batch + B_batch.transpose(-2, -1)) / 2.0

        # compute A^{-1/2}
        # eigen-decomposition of A (L_A: eigenvalues, Q_A: eigenvectors)
        L_A, Q_A = torch.linalg.eigh(A_sym)
        
        #clamp eigenvalues for numerical stability
        L_A_clamped = torch.clamp(L_A, min=epsilon)
        
        # compute L_A^{-1/2}
        L_A_inv_sqrt = L_A_clamped.pow(-0.5)
        
        # reconstruct A^{-1/2} = Q_A @ diag(L_A^{-1/2}) @ Q_A^T
        A_inv_sqrt = Q_A @ torch.diag_embed(L_A_inv_sqrt) @ Q_A.transpose(-2, -1)



        # compute C = A^{-1/2} @ B @ A^{-1/2}
        C_intermediate = A_inv_sqrt @ B_sym 
        C = C_intermediate @ A_inv_sqrt
        
        # Ensure C symmetric before eigh
        C_sym = (C + C.transpose(-2, -1)) / 2.0

        # compute logarithms of eigenvalues of C_sym
        L_C, _ = torch.linalg.eigh(C_sym) # eigenvalues of C
        
        # clamp eigenvalues for numerical stability (before log)
        L_C_clamped = torch.clamp(L_C, min=epsilon)
        
        # logarithms of eigenvalues
        log_L_C = torch.log(L_C_clamped)



        # compute the final distance
        # squared logarithms of eigenvalues
        log_L_C_sq = log_L_C.pow(2)
        
        # sum of squared logarithms for each matrix in the batch
        sum_log_L_C_sq = torch.sum(log_L_C_sq, dim=-1)
        
        # square root of the sum. clamp to prevent sqrt of tiny negative numbers from precision errors!!
        distances = torch.sqrt(torch.clamp(sum_log_L_C_sq, min=0.0))

        return distances

    # adding reconstruction term; forgotten before
    def loss_function(self, d_logit_fake, d_logit_fake_prior, mu, logvar, beta, recon_x, x, z, gamma, recon_weight=1.0):
        kl_loss = -0.5 * torch.mean(torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1))
        g_adv_recon = F.binary_cross_entropy_with_logits(d_logit_fake, torch.ones_like(d_logit_fake))
        g_adv_prior = F.binary_cross_entropy_with_logits(d_logit_fake_prior, torch.ones_like(d_logit_fake_prior))
        g_adv_loss = 0.5 * (g_adv_recon + g_adv_prior)
        recon_loss = torch.mean(self.distance_riemann_pytorch(recon_x, x) ** 2)

        # forces aggregate posterior moments to match N(0,I) exactly; KL/adversarial pressure alone is too soft for this
        z_mean = z.mean(dim=0)
        cov_z = torch.cov(z.T)
        identity = torch.eye(cov_z.shape[0], device=z.device)
        moment_loss = torch.sum(z_mean ** 2) + torch.sum((cov_z - identity) ** 2)

        total_loss = g_adv_loss + beta * kl_loss + recon_weight * recon_loss # + gamma * moment_loss, a little change but not significant
        return total_loss, g_adv_loss, kl_loss, recon_loss, gamma * moment_loss
    
    

    def train_model(self, train_loader, epochs, device, beta_start, beta_end, gamma, early_stopping_patience, seed=11):
        torch.manual_seed(seed)
        np.random.seed(seed)
        self.train()

        history = {'loss': [], 'g_adv_loss': [], 'kl_loss': [], 'd_loss': [], 'learning_rate': [], 'epoch': []}

        opt_G = torch.optim.AdamW(itertools.chain(self.encoder.parameters(), self.decoder.parameters()),
                                lr=1e-4, weight_decay=1e-6)
        opt_D = torch.optim.AdamW(self.discriminator.parameters(), lr=1e-4, weight_decay=1e-6)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt_G, mode='min', factor=0.5, patience=20)

        ref_data = [data for data, _ in train_loader]
        if ref_data:
            all_data = torch.cat(ref_data, dim=0).to(device).float()
            self.set_reference_point(all_data)

        best_loss = float('inf')
        best_state_dict = None
        patience_counter = 0

        for epoch in range(epochs):
            total_loss = g_adv_total = kl_total = d_total = 0
            n_batches = 0

            for data, _ in train_loader:
                data = data.to(device).float()
                beta = beta_start + (beta_end - beta_start) * min(1.0, epoch / 300)

                recon_x, z, mu, logvar, h_enc, h_dec = self(data)

                z_prior = 2.0 * torch.randn(data.size(0), self.latent_dim, device=device)  # match generation scale (diversity_scale 2.2) so decoder sees large codes during training
                _, h_dec_prior = self.decode(z_prior)

                d_logit_fake = self.discriminator(h_dec)
                d_logit_fake_prior = self.discriminator(h_dec_prior)
                # ties decoder output scale to real data; loss had none before, so generator scale was unconstrained
                g_loss, g_adv, kl, recon, moment = self.loss_function(d_logit_fake, d_logit_fake_prior, mu, logvar, beta, recon_x, data, z, gamma)

                opt_G.zero_grad()
                g_loss.backward()
                torch.nn.utils.clip_grad_norm_(list(self.encoder.parameters()) + list(self.decoder.parameters()), 1.0)
                opt_G.step()

                d_logit_real = self.discriminator(h_enc.detach())
                d_logit_fake_det = self.discriminator(h_dec.detach())
                d_logit_fake_prior_det = self.discriminator(h_dec_prior.detach())
                d_loss = (F.binary_cross_entropy_with_logits(d_logit_real, torch.ones_like(d_logit_real))
                        + 0.5 * (F.binary_cross_entropy_with_logits(d_logit_fake_det, torch.zeros_like(d_logit_fake_det))
                        + F.binary_cross_entropy_with_logits(d_logit_fake_prior_det, torch.zeros_like(d_logit_fake_prior_det))))

                opt_D.zero_grad()
                d_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.discriminator.parameters(), 1.0)
                opt_D.step()

                total_loss += g_loss.item()
                g_adv_total += g_adv.item()
                kl_total += kl.item()
                d_total += d_loss.item()
                n_batches += 1

            if n_batches > 0:
                avg_loss = total_loss / n_batches
                current_lr = opt_G.param_groups[0]['lr']

                history['loss'].append(float(avg_loss))
                history['g_adv_loss'].append(float(g_adv_total / n_batches))
                history['kl_loss'].append(float(kl_total / n_batches))
                history['d_loss'].append(float(d_total / n_batches))
                history['learning_rate'].append(current_lr)
                history['epoch'].append(epoch)

                scheduler.step(avg_loss)

                if avg_loss < best_loss:
                    best_loss = avg_loss
                    best_state_dict = copy.deepcopy(self.state_dict())
                    patience_counter = 0
                else:
                    patience_counter += 1

                if patience_counter >= early_stopping_patience:
                    print(f'Early stopping at epoch {epoch}')
                    self.load_state_dict(best_state_dict)
                    break

                if epoch % 10 == 0:
                    print(f'Epoch {epoch}: G={avg_loss:.4f}, D={d_total/n_batches:.4f}, '
                        f'KL={kl_total/n_batches:.4f}, LR={current_lr:.6f}, Patience={patience_counter}')

        if best_state_dict is not None:
            self.load_state_dict(best_state_dict)

        history['best_loss'] = best_loss
        return self, history