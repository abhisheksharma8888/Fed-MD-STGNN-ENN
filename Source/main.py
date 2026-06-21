"""
Fed-MD-STGNN-EN v3 + FedSGKD
Federated Sparse Graph Knowledge Distillation


"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import MinMaxScaler
from scipy.spatial.distance import cdist
import zlib
import copy
import warnings
import time
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['figure.dpi'] = 120
import os

warnings.filterwarnings("ignore")
torch.manual_seed(42)
np.random.seed(42)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")


# ══════════════════════════════════════════════════════════════════════════════
# DATASET & DATA LOADING
# ══════════════════════════════════════════════════════════════════════════════

class AQIDataset(Dataset):
    def __init__(self, X, Y):
        self.X = torch.FloatTensor(X)
        self.Y = torch.FloatTensor(Y)
    def __len__(self): return len(self.X)
    def __getitem__(self, i): return self.X[i], self.Y[i]


def load_and_preprocess(csv_path, time_steps=12):
    print("  Loading CSV ...")
    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip().str.lower()
    df["date"] = pd.to_datetime(df["date"], dayfirst=True, errors="coerce")
    df = df.dropna(subset=["date"]).sort_values(["city", "date"]).reset_index(drop=True)

    station_names = sorted(df["city"].unique().tolist())
    num_stations = len(station_names)
    feature_cols = ["co", "no", "no2", "o3", "so2", "pm2_5", "pm10", "nh3"]
    target_col = "aqi"
    all_dates = sorted(df["date"].unique())
    print(f"  Found {num_stations} stations, {len(all_dates)} dates")

    station_dfs = {}
    for city in station_names:
        city_df = df[df["city"] == city].set_index("date")[feature_cols + [target_col]]
        city_df = city_df[~city_df.index.duplicated(keep="first")]
        station_dfs[city] = city_df

    common_index = pd.DatetimeIndex(all_dates)
    aligned = {}
    for city in station_names:
        city_df = station_dfs[city].reindex(common_index)
        city_df = city_df.fillna(method="ffill").fillna(method="bfill").fillna(0)
        aligned[city] = city_df

    num_dates = len(common_index)
    num_features = len(feature_cols)
    features_raw = np.zeros((num_dates, num_stations, num_features), dtype=np.float32)
    aqi_raw = np.zeros((num_dates, num_stations), dtype=np.float32)
    for j, city in enumerate(station_names):
        features_raw[:, j, :] = aligned[city][feature_cols].values.astype(np.float32)
        aqi_raw[:, j] = aligned[city][target_col].values.astype(np.float32)

    feature_scaler = MinMaxScaler()
    feat_scaled = feature_scaler.fit_transform(features_raw.reshape(-1, num_features))
    features_scaled = feat_scaled.reshape(num_dates, num_stations, num_features)

    aqi_scaler = MinMaxScaler()
    aqi_scaled = aqi_scaler.fit_transform(aqi_raw)

    num_samples = num_dates - time_steps
    X = np.zeros((num_samples, time_steps, num_stations, num_features), dtype=np.float32)
    Y = np.zeros((num_samples, num_stations), dtype=np.float32)
    for i in range(num_samples):
        X[i] = features_scaled[i: i + time_steps]
        Y[i] = aqi_scaled[i + time_steps]

    print(f"  X: {X.shape}, Y: {Y.shape}")
    return X, Y, aqi_scaler, station_names, feature_cols


# ══════════════════════════════════════════════════════════════════════════════
# MULTI-DISTANCE GRAPH BUILDER
# ══════════════════════════════════════════════════════════════════════════════

class MultiDistanceGraphBuilder:
    def __init__(self, sigma=1.0, edr_epsilon=0.1, dtw_band_frac=0.2):
        self.sigma = sigma; self.edr_epsilon = edr_epsilon; self.dtw_band_frac = dtw_band_frac

    def _vectors(self, X):
        M = X.mean(axis=0); return M.transpose(1, 0, 2).reshape(M.shape[1], -1)

    def _series(self, X): return X.mean(axis=(0, 3)).T

    def _to_adj(self, D):
        A = np.exp(-(D ** 2) / (self.sigma ** 2)); np.fill_diagonal(A, 1.0); return A

    @staticmethod
    def _dtw_band(s, t, band):
        n = len(s); M = np.full((n+1, n+1), np.inf); M[0,0] = 0
        for i in range(1, n+1):
            for j in range(max(1, i-band), min(n, i+band)+1):
                M[i,j] = abs(s[i-1]-t[j-1]) + min(M[i-1,j], M[i,j-1], M[i-1,j-1])
        return M[n, n]

    def _edr_band(self, s, t, eps, band):
        n = len(s); dp = np.full((n+1, n+1), np.inf); dp[0,0] = 0
        for i in range(1, n+1): dp[i,0] = i
        for j in range(1, n+1): dp[0,j] = j
        for i in range(1, n+1):
            for j in range(max(1, i-band), min(n, i+band)+1):
                c = 0 if abs(s[i-1]-t[j-1]) < eps else 1
                dp[i,j] = min(dp[i-1,j]+1, dp[i,j-1]+1, dp[i-1,j-1]+c)
        return dp[n, n]

    def build(self, X):
        V = self._vectors(X); S = self._series(X)
        N, T = S.shape; band = max(2, int(T * self.dtw_band_frac))

        print("  ↳ Euclidean...", end="", flush=True); t0=time.time()
        D1 = cdist(V, V, "euclidean"); print(f" {time.time()-t0:.1f}s")

        print("  ↳ DTW...", end="", flush=True); t0=time.time()
        D2 = np.zeros((N,N))
        for i in range(N):
            for j in range(i+1,N): D2[i,j]=D2[j,i]=self._dtw_band(S[i],S[j],band)
        print(f" {time.time()-t0:.1f}s")

        print("  ↳ EDR...", end="", flush=True); t0=time.time()
        D3 = np.zeros((N,N))
        for i in range(N):
            for j in range(i+1,N): D3[i,j]=D3[j,i]=self._edr_band(S[i],S[j],self.edr_epsilon,band)
        print(f" {time.time()-t0:.1f}s")

        print("  ↳ FFT...", end="", flush=True); t0=time.time()
        D4 = cdist(np.abs(np.fft.rfft(S,axis=1)), np.abs(np.fft.rfft(S,axis=1)), "euclidean")
        print(f" {time.time()-t0:.1f}s")

        print("  ↳ Compression...", end="", flush=True); t0=time.time()
        C_=[len(zlib.compress(S[i].tobytes())) for i in range(N)]
        D5=np.zeros((N,N))
        for i in range(N):
            for j in range(i+1,N):
                cij=len(zlib.compress(np.concatenate([S[i],S[j]]).tobytes()))
                D5[i,j]=D5[j,i]=(cij-min(C_[i],C_[j]))/(max(C_[i],C_[j])+1e-8)
        print(f" {time.time()-t0:.1f}s")

        print("  ↳ CID...", end="", flush=True); t0=time.time()
        diffs=np.diff(S,axis=1); CE=np.sqrt(np.sum(diffs**2,axis=1))
        ED=cdist(S,S,"euclidean"); D6=np.zeros((N,N))
        for i in range(N):
            for j in range(i+1,N): D6[i,j]=D6[j,i]=ED[i,j]*max(CE[i],CE[j])/(min(CE[i],CE[j])+1e-8)
        print(f" {time.time()-t0:.1f}s")

        A_list=[]
        for D in [D1,D2,D3,D4,D5,D6]:
            A_list.append(torch.FloatTensor(self._to_adj(D/(D.max()+1e-8))))
        return A_list


def precompute_laplacians(A_list, dev):
    L_list=[]
    for A in A_list:
        A=A.to(dev); d=A.sum(-1)
        d_inv=torch.where(d>0,d.pow(-0.5),torch.zeros_like(d))
        D=torch.diag(d_inv); L=torch.eye(A.size(0),device=dev)-D@A@D
        L_list.append(L)
    return L_list


# ══════════════════════════════════════════════════════════════════════════════
# DIFFERENTIABLE SPARSE GRAPH LEARNING
# ══════════════════════════════════════════════════════════════════════════════

class DifferentiableSparseGraphLearner(nn.Module):
    def __init__(self, num_nodes, embed_dim=16, num_graphs=6, top_k_ratio=0.4,
                 temperature=0.5):
        super().__init__()
        self.num_nodes = num_nodes
        self.num_graphs = num_graphs
        self.top_k_ratio = top_k_ratio
        self.temperature = temperature
        self.embed_dim = embed_dim

        self.edge_scores = nn.ParameterList([
            nn.Parameter(torch.zeros(num_nodes, num_nodes))
            for _ in range(num_graphs)
        ])
        self.node_embed = nn.Parameter(torch.randn(num_nodes, embed_dim) * 0.01)
        self.alpha = nn.Parameter(torch.zeros(num_graphs))
        self.proj = nn.ModuleList([
            nn.Linear(embed_dim, embed_dim, bias=False) for _ in range(num_graphs)
        ])
        self.sparsity_target = top_k_ratio

    def _get_scores(self, graph_idx, N_actual):
        """Slice or pad edge_scores to match actual node count."""
        if N_actual <= self.edge_scores[graph_idx].size(0):
            return self.edge_scores[graph_idx][:N_actual, :N_actual]
        else:
            pad = N_actual - self.edge_scores[graph_idx].size(0)
            return F.pad(self.edge_scores[graph_idx], (0, pad, 0, pad), value=0.0)

    def _get_embed(self, N_actual):
        """Slice or pad node embeddings to match actual node count."""
        if N_actual <= self.node_embed.size(0):
            return self.node_embed[:N_actual]
        else:
            pad = N_actual - self.node_embed.size(0)
            return F.pad(self.node_embed, (0, 0, 0, pad), value=0.0)

    def _sparse_mask(self, scores, training=True):
        N = scores.size(0)
        K = max(2, int(N * self.top_k_ratio))
        if training:
            noise = -torch.log(-torch.log(torch.rand_like(scores) + 1e-8) + 1e-8)
            noisy_scores = (scores + noise) / self.temperature
            mask = torch.sigmoid(noisy_scores)
            kth = max(1, N - K)
            threshold = scores.kthvalue(kth, dim=1, keepdim=True).values
            mask = mask * torch.sigmoid(10 * (scores - threshold))
        else:
            topk_vals, topk_idx = scores.topk(min(K, N), dim=1)
            mask = torch.zeros_like(scores)
            mask.scatter_(1, topk_idx, 1.0)
        mask = (mask + mask.t()) / 2
        return mask.clamp(0, 1)

    def _compute_laplacian(self, A):
        d = A.sum(-1)
        d_inv = torch.where(d > 0, d.pow(-0.5), torch.zeros_like(d))
        D = torch.diag(d_inv)
        return torch.eye(A.size(0), device=A.device) - D @ A @ D

    def forward(self, A_fixed_list, L_fixed_list):
        L_sparse_list = []
        masks = []
        total_sparsity_loss = torch.tensor(0.0, device=L_fixed_list[0].device)
        N_actual = A_fixed_list[0].size(0)

        for i in range(self.num_graphs):
            A_fixed = A_fixed_list[i]

            scores_i = self._get_scores(i, N_actual)
            mask = self._sparse_mask(scores_i, self.training)
            masks.append(mask.detach())

            A_sparse = A_fixed * mask
            A_sparse = A_sparse + torch.eye(N_actual, device=A_sparse.device) * 0.1
            L_sparse = self._compute_laplacian(A_sparse)

            embed_i = self._get_embed(N_actual)
            E = self.proj[i](embed_i)
            scores = E @ E.t() / (self.embed_dim ** 0.5)
            A_learned = torch.softmax(scores, dim=-1)
            L_learned = self._compute_laplacian(A_learned)

            alpha_i = torch.sigmoid(self.alpha[i])
            L_sparse_list.append((1 - alpha_i) * L_sparse + alpha_i * L_learned)

            total_sparsity_loss = total_sparsity_loss + (mask.mean() - self.sparsity_target) ** 2

        return L_sparse_list, total_sparsity_loss, masks

    def get_sparsity_stats(self, A_fixed_list):
        stats = []
        N_actual = A_fixed_list[0].size(0)
        with torch.no_grad():
            for i in range(self.num_graphs):
                scores_i = self._get_scores(i, N_actual)
                mask = self._sparse_mask(scores_i, training=False)
                density = mask.sum().item() / (N_actual ** 2)
                stats.append({
                    'graph': i, 'density': density,
                    'edges_kept': int(mask.sum().item()),
                    'edges_total': N_actual ** 2,
                    'alpha': torch.sigmoid(self.alpha[i]).item()
                })
        return stats


# ══════════════════════════════════════════════════════════════════════════════
# KNOWLEDGE DISTILLATION LOSS
# ══════════════════════════════════════════════════════════════════════════════

class KnowledgeDistillationLoss(nn.Module):
    def __init__(self, lambda_mae=0.3, lambda_rmse=0.5, lambda_tc=0.2,
                 beta_distill=0.3, gamma_sparsity=0.1):
        super().__init__()
        self.lambda_mae = lambda_mae
        self.lambda_rmse = lambda_rmse
        self.lambda_tc = lambda_tc
        self.beta_distill = beta_distill
        self.gamma_sparsity = gamma_sparsity

    def forward(self, pred, target, teacher_pred=None, sparsity_loss=None,
                prev_pred=None):
        mae = F.l1_loss(pred, target)
        rmse = torch.sqrt(F.mse_loss(pred, target) + 1e-8)

        tc = torch.tensor(0.0, device=pred.device)
        if prev_pred is not None and prev_pred.shape == pred.shape:
            tc = F.l1_loss(pred, prev_pred) * 0.1

        task_loss = self.lambda_mae * mae + self.lambda_rmse * rmse + self.lambda_tc * tc

        distill_loss = torch.tensor(0.0, device=pred.device)
        if teacher_pred is not None and teacher_pred.shape == pred.shape:
            distill_loss = F.mse_loss(pred, teacher_pred.detach())

        sparse_loss = sparsity_loss if sparsity_loss is not None else torch.tensor(0.0, device=pred.device)

        total = ((1 - self.beta_distill) * task_loss
                 + self.beta_distill * distill_loss
                 + self.gamma_sparsity * sparse_loss)

        return total, {
            'mae': mae.item(), 'rmse': rmse.item(), 'tc': tc.item(),
            'task': task_loss.item(), 'distill': distill_loss.item(),
            'sparse': sparse_loss.item(), 'total': total.item()
        }


# ══════════════════════════════════════════════════════════════════════════════
# BASE COMPONENTS
# ══════════════════════════════════════════════════════════════════════════════

class MixHopGraphConv(nn.Module):
    def __init__(self, c_in, c_out, hops=3, alpha=0.1, drop=0.3):
        super().__init__()
        self.hops = hops; self.alpha = alpha
        self.w = nn.Parameter(torch.ones(hops) / hops)
        self.lin = nn.Linear(c_in, c_out); self.drop = nn.Dropout(drop)
    def forward(self, H, L):
        M = H; S = self.w[0] * M
        for k in range(1, self.hops):
            M = self.alpha * H + (1-self.alpha) * torch.einsum("mn,bnc->bmc", L, M)
            S = S + self.w[k] * M
        return self.lin(self.drop(S))


class TemporalConv(nn.Module):
    def __init__(self, c_in, c_out, dil=2, drop=0.3):
        super().__init__()
        self.fk3=nn.Conv1d(c_in,c_out,3,dilation=dil,padding=dil)
        self.gk3=nn.Conv1d(c_in,c_out,3,dilation=dil,padding=dil)
        self.fk5=nn.Conv1d(c_in,c_out,5,dilation=dil,padding=2*dil)
        self.gk5=nn.Conv1d(c_in,c_out,5,dilation=dil,padding=2*dil)
        self.drop=nn.Dropout(drop)
        self.res=nn.Conv1d(c_in,c_out,1) if c_in!=c_out else nn.Identity()
    def forward(self, x):
        h3=torch.tanh(self.fk3(x))*torch.sigmoid(self.gk3(x))
        h5=torch.tanh(self.fk5(x))*torch.sigmoid(self.gk5(x))
        ml=min(h3.size(-1),h5.size(-1),x.size(-1))
        return self.drop(h3[...,:ml]+h5[...,:ml]+self.res(x)[...,:ml])


class STGNNBranch(nn.Module):
    def __init__(self, c_in, hid=16, blocks=3, hops=3, alpha=0.1, drop=0.3):
        super().__init__()
        self.gc=nn.ModuleList(); self.tc=nn.ModuleList(); self.block_gates=nn.ModuleList()
        for i in range(blocks):
            ci=c_in if i==0 else hid
            self.gc.append(MixHopGraphConv(ci,hid,hops,alpha,drop))
            self.tc.append(TemporalConv(hid,hid,2,drop))
            if i>0: self.block_gates.append(nn.Sequential(nn.Linear(hid*2,hid),nn.Sigmoid()))
    def forward(self, X, L):
        B,T,N,F=X.shape; H=X; prev_H=None
        for idx,(g,t) in enumerate(zip(self.gc,self.tc)):
            B_,T_,N_,C_=H.shape
            H_gc=g(H.reshape(B_*T_,N_,C_),L); cn=H_gc.size(-1)
            H_gc=H_gc.reshape(B_,T_,N_,cn)
            H_tc=t(H_gc.permute(0,2,3,1).reshape(B_*N_,cn,T_)); tn=H_tc.size(-1)
            H_new=H_tc.reshape(B_,N_,cn,tn).permute(0,3,1,2)
            if (prev_H is not None and idx-1<len(self.block_gates)
                and prev_H.shape[1]==H_new.shape[1] and prev_H.shape[2]==H_new.shape[2]
                and prev_H.shape[3]==H_new.shape[3]):
                combined=torch.cat([H_new,prev_H],dim=-1)
                H_new=self.block_gates[idx-1](combined)*H_new+(1-self.block_gates[idx-1](combined))*prev_H
            prev_H=H_new; H=H_new
        return H


class TemporalAttentionPooling(nn.Module):
    def __init__(self, hidden_dim, num_heads=4):
        super().__init__()
        self.attn_score=nn.Sequential(nn.Linear(hidden_dim,hidden_dim//2),nn.Tanh(),nn.Linear(hidden_dim//2,1))
        self.layer_norm=nn.LayerNorm(hidden_dim)
    def forward(self, H):
        B,T,N,C=H.shape
        H_flat=H.permute(0,2,1,3).reshape(B*N,T,C)
        attn=torch.softmax(self.attn_score(H_flat),dim=1)
        out=(H_flat*attn).sum(dim=1).reshape(B,N,C)
        return self.layer_norm(out+H.mean(dim=1))


class CrossBranchAttentionFusion(nn.Module):
    def __init__(self, hidden_dim, num_branches=6, num_heads=4, dropout=0.3):
        super().__init__()
        self.num_branches=num_branches; self.hidden_dim=hidden_dim
        self.num_heads=num_heads; self.head_dim=hidden_dim//num_heads
        self.branch_embed=nn.Parameter(torch.randn(num_branches,hidden_dim)*0.01)
        self.q_proj=nn.Linear(hidden_dim,hidden_dim)
        self.k_proj=nn.Linear(hidden_dim,hidden_dim)
        self.v_proj=nn.Linear(hidden_dim,hidden_dim)
        self.out_proj=nn.Linear(hidden_dim,hidden_dim)
        self.ff=nn.Sequential(nn.Linear(hidden_dim,hidden_dim*2),nn.GELU(),
                              nn.Dropout(dropout),nn.Linear(hidden_dim*2,hidden_dim),nn.Dropout(dropout))
        self.norm1=nn.LayerNorm(hidden_dim); self.norm2=nn.LayerNorm(hidden_dim)
        self.fusion_proj=nn.Linear(num_branches*hidden_dim,hidden_dim)
        self.dropout=nn.Dropout(dropout)
    def forward(self, branch_outputs):
        B,N,H=branch_outputs[0].shape
        stacked=torch.stack(branch_outputs,dim=2)+self.branch_embed.unsqueeze(0).unsqueeze(0)
        tokens=stacked.reshape(B*N,self.num_branches,H); Br=B*N
        Q=self.q_proj(tokens).reshape(Br,self.num_branches,self.num_heads,self.head_dim).permute(0,2,1,3)
        K=self.k_proj(tokens).reshape(Br,self.num_branches,self.num_heads,self.head_dim).permute(0,2,1,3)
        V=self.v_proj(tokens).reshape(Br,self.num_branches,self.num_heads,self.head_dim).permute(0,2,1,3)
        scores=torch.matmul(Q,K.transpose(-2,-1))/(self.head_dim**0.5)
        attn_w=self.dropout(torch.softmax(scores,dim=-1))
        attn_out=torch.matmul(attn_w,V).permute(0,2,1,3).reshape(Br,self.num_branches,H)
        attn_out=self.out_proj(attn_out)
        tokens=self.norm1(tokens+attn_out); tokens=self.norm2(tokens+self.ff(tokens))
        fused=self.fusion_proj(tokens.reshape(Br,self.num_branches*H))
        return fused.reshape(B,N,H), attn_w.mean(dim=1)


# ══════════════════════════════════════════════════════════════════════════════
# ★ FIXED: STATION-AWARE DUAL-PATH OUTPUT — fully N-independent
# ══════════════════════════════════════════════════════════════════════════════

class StationAwareDualPathOutput(nn.Module):
    """
    Path 1: Per-station MLP   (B, N, H) → (B, N, 1) → (B, N)
    Path 2: Global context     (B, N, H) → attn-pool → (B, H) → expand → (B, N, 2H) → MLP → (B, N, 1) → (B, N)
    Gate:   learned per-station blend

    ★ KEY FIX: Both paths output (B, N) using ONLY per-station operations.
    NO fixed Linear(H, N_stations) anywhere — fully N-independent.
    Works with ANY number of stations (different clients, different N).
    """
    def __init__(self, hidden_dim, dropout=0.3):
        super().__init__()
        # Path 1: per-station prediction (applied to each station independently)
        self.station_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(hidden_dim, 1)
        )
        # Path 2: global context → broadcast back to each station
        self.station_attn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2), nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1)
        )
        # ★ FIX: per-station MLP that takes [station_feat; global_feat] → 1 value
        # This is N-independent: same MLP applied to each station
        self.global_station_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(hidden_dim, 1)
        )
        # Gate: per-station blend of local vs global
        self.gate_net = nn.Sequential(
            nn.Linear(hidden_dim + 1, hidden_dim // 2), nn.GELU(),
            nn.Linear(hidden_dim // 2, 1), nn.Sigmoid()
        )

    def forward(self, F_in):
        """F_in: (B, N, H) → (B, N) — works for ANY N."""
        B, N, H = F_in.shape

        # Path 1: per-station prediction
        path1 = self.station_mlp(F_in).squeeze(-1)                    # (B, N)

        # Path 2: global context
        attn_scores = self.station_attn(F_in)                         # (B, N, 1)
        attn_weights = torch.softmax(attn_scores, dim=1)              # (B, N, 1)
        global_feat = (F_in * attn_weights).sum(dim=1)                # (B, H)

        # ★ FIX: broadcast global_feat to each station and concat
        global_expanded = global_feat.unsqueeze(1).expand(B, N, H)    # (B, N, H)
        combined = torch.cat([F_in, global_expanded], dim=-1)         # (B, N, 2H)
        path2 = self.global_station_mlp(combined).squeeze(-1)         # (B, N)

        # Learned gate per station
        gate_input = torch.cat([F_in, path1.unsqueeze(-1)], dim=-1)   # (B, N, H+1)
        gate = self.gate_net(gate_input).squeeze(-1)                  # (B, N)

        return gate * path1 + (1 - gate) * path2


# ══════════════════════════════════════════════════════════════════════════════
# COMPLETE MODEL: v3 + FedSGKD
# ══════════════════════════════════════════════════════════════════════════════

class MDSTGNN_EN_v3(nn.Module):
    def __init__(self, n_feat, n_stations, hid=32, blocks=3, hops=3,
                 alpha=0.1, n_branches=6, drop=0.3, num_heads=4,
                 top_k_ratio=0.4, temperature=0.5):
        super().__init__()
        self.n_branches = n_branches
        self.n_stations = n_stations
        self.hid = hid

        self.sparse_graph = DifferentiableSparseGraphLearner(
            n_stations, embed_dim=hid, num_graphs=n_branches,
            top_k_ratio=top_k_ratio, temperature=temperature
        )
        self.branches = nn.ModuleList([
            STGNNBranch(n_feat, hid, blocks, hops, alpha, drop)
            for _ in range(n_branches)
        ])
        self.tap = TemporalAttentionPooling(hid, num_heads)
        self.cbaf = CrossBranchAttentionFusion(hid, n_branches, num_heads, drop)
        # ★ FIX: SADP is now N-independent (no n_stations parameter)
        self.sadp = StationAwareDualPathOutput(hid, drop)

    def forward(self, X, L_list, A_list=None):
        if A_list is not None:
            L_sparse, sparsity_loss, _ = self.sparse_graph(A_list, L_list)
        else:
            L_sparse = L_list
            sparsity_loss = torch.tensor(0.0, device=X.device)

        branch_outs = []
        for i, branch in enumerate(self.branches):
            H = branch(X, L_sparse[i])
            branch_outs.append(self.tap(H))

        fused, _ = self.cbaf(branch_outs)
        output = self.sadp(fused)
        return output, sparsity_loss

    def get_shared_state(self):
        return {k: v.clone() for k, v in self.state_dict().items()}

    def load_shared_state(self, shared):
        cur = self.state_dict()
        for k, v in shared.items():
            if k in cur and cur[k].shape == v.shape:
                cur[k] = v.clone()
        self.load_state_dict(cur)


# ══════════════════════════════════════════════════════════════════════════════
# BASELINE MODELS
# ══════════════════════════════════════════════════════════════════════════════

class LSTMBaseline(nn.Module):
    def __init__(self, n_feat, n_stations, hid=64, layers=2, drop=0.3):
        super().__init__()
        self.lstm=nn.LSTM(n_stations*n_feat,hid,layers,batch_first=True,dropout=drop)
        self.fc=nn.Sequential(nn.Linear(hid,64),nn.ReLU(),nn.Dropout(drop),nn.Linear(64,n_stations))
    def forward(self, X, L=None, A=None):
        B,T,N,F=X.shape; return self.fc(self.lstm(X.reshape(B,T,N*F))[0][:,-1,:]), torch.tensor(0.0)

class GRUBaseline(nn.Module):
    def __init__(self, n_feat, n_stations, hid=64, layers=2, drop=0.3):
        super().__init__()
        self.gru=nn.GRU(n_stations*n_feat,hid,layers,batch_first=True,dropout=drop)
        self.fc=nn.Sequential(nn.Linear(hid,64),nn.ReLU(),nn.Dropout(drop),nn.Linear(64,n_stations))
    def forward(self, X, L=None, A=None):
        B,T,N,F=X.shape; return self.fc(self.gru(X.reshape(B,T,N*F))[0][:,-1,:]), torch.tensor(0.0)

class SingleGraphSTGNN(nn.Module):
    def __init__(self, n_feat, n_stations, hid=32, blocks=3, drop=0.3):
        super().__init__()
        self.branch=STGNNBranch(n_feat,hid,blocks,3,0.1,drop)
        # ★ FIX: output 1 value per station, not n_stations
        self.fc=nn.Sequential(nn.Linear(hid,64),nn.ReLU(),nn.Dropout(drop),nn.Linear(64,1))
    def forward(self, X, L=None, A=None):
        out=self.branch(X,L[0]).mean(dim=1)  # (B,N,hid)
        return self.fc(out).squeeze(-1), torch.tensor(0.0)  # (B,N)

class MDSTGNN_EN_v1(nn.Module):
    def __init__(self, n_feat, n_stations, hid=32, blocks=3, hops=3, alpha=0.1, n_br=6, drop=0.3):
        super().__init__()
        self.branches=nn.ModuleList([STGNNBranch(n_feat,hid,blocks,hops,alpha,drop) for _ in range(n_br)])
        self.cnn=nn.Sequential(nn.Conv1d(n_br*hid,64,3,padding=1),nn.ReLU(),nn.Dropout(drop),
                               nn.Conv1d(64,32,3,padding=1),nn.ReLU(),nn.Dropout(drop))
        self.pool=nn.AdaptiveAvgPool1d(1)
        self.mlp=nn.Sequential(nn.Linear(32,128),nn.ReLU(),nn.Dropout(drop),
                               nn.Linear(128,64),nn.ReLU(),nn.Dropout(drop),nn.Linear(64,n_stations))
    def forward(self, X, L, A=None):
        outs=[br(X,L[i]).mean(dim=1) for i,br in enumerate(self.branches)]
        F_cat=torch.cat(outs,dim=-1)
        x=self.cnn(F_cat.permute(0,2,1)); x=self.pool(x).squeeze(-1)
        return self.mlp(x), torch.tensor(0.0)


# ══════════════════════════════════════════════════════════════════════════════
# FEDERATED SERVER
# ══════════════════════════════════════════════════════════════════════════════

class FedSGKDServer:
    def __init__(self, global_model, client_weights):
        self.global_model = global_model
        self.client_weights = client_weights
        self.global_state = global_model.get_shared_state()

    def aggregate(self, client_states, client_edge_scores=None):
        # 1. Weight aggregation
        new_state = {}
        for key in self.global_state:
            tensors = []
            for i in range(len(client_states)):
                if key in client_states[i] and client_states[i][key].shape == self.global_state[key].shape:
                    tensors.append(self.client_weights[i] * client_states[i][key].float())
            new_state[key] = sum(tensors) if tensors else self.global_state[key]
        self.global_state = new_state
        self.global_model.load_shared_state(new_state)

        # 2. Graph Consensus — only if all clients have same-sized graphs
        if client_edge_scores is not None and len(client_edge_scores) > 0:
            num_graphs = len(client_edge_scores[0])
            shapes_match = all(
                client_edge_scores[i][g].shape == client_edge_scores[0][g].shape
                for i in range(len(client_edge_scores))
                for g in range(num_graphs)
            )
            if shapes_match:
                with torch.no_grad():
                    for g in range(num_graphs):
                        avg_score = sum(
                            self.client_weights[i] * client_edge_scores[i][g]
                            for i in range(len(client_edge_scores))
                        )
                        if g < len(self.global_model.sparse_graph.edge_scores):
                            self.global_model.sparse_graph.edge_scores[g].data = avg_score
                self.global_state = self.global_model.get_shared_state()

        return self.global_state


# ══════════════════════════════════════════════════════════════════════════════
# FEDERATED CLIENT
# ══════════════════════════════════════════════════════════════════════════════

class FedSGKDClient:
    def __init__(self, client_id, city_indices, X_all, Y_all, station_names,
                 n_feat, hid, blocks, hops, alpha, drop, num_heads,
                 top_k_ratio, temperature):
        self.client_id = client_id
        self.city_indices = city_indices
        self.city_names = [station_names[i] for i in city_indices]
        self.n_stations = len(city_indices)

        self.X = X_all[:, :, city_indices, :]
        self.Y = Y_all[:, city_indices]

        n = len(self.X)
        nt = int(0.7 * n); nv = int(0.15 * n)
        self.train_loader = DataLoader(AQIDataset(self.X[:nt], self.Y[:nt]), 32, shuffle=True)
        self.val_loader = DataLoader(AQIDataset(self.X[nt:nt+nv], self.Y[nt:nt+nv]), 32)
        self.test_loader = DataLoader(AQIDataset(self.X[nt+nv:], self.Y[nt+nv:]), 32)
        self.n_train = nt

        print(f"    Client {client_id}: building graphs for {self.city_names}...")
        gb = MultiDistanceGraphBuilder(sigma=1.0, edr_epsilon=0.1)
        self.A_list = [A.to(device) for A in gb.build(self.X)]
        self.L_list = precompute_laplacians(self.A_list, device)

        self.model = MDSTGNN_EN_v3(
            n_feat, self.n_stations, hid, blocks, hops, alpha, 6, drop,
            num_heads, top_k_ratio, temperature
        ).to(device)

    def local_train(self, global_state, teacher_model, local_epochs, lr, wd,
                    mu=0.01, beta_distill=0.3):
        self.model.load_shared_state(global_state)
        global_params = {k: v.clone() for k, v in global_state.items()}

        optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=wd)
        criterion = KnowledgeDistillationLoss(
            lambda_mae=0.3, lambda_rmse=0.5, lambda_tc=0.2,
            beta_distill=beta_distill, gamma_sparsity=0.1
        )

        self.model.train()
        epoch_losses = []
        for ep in range(local_epochs):
            ep_loss = 0; n_samples = 0; prev_pred = None
            for Xb, Yb in self.train_loader:
                Xb, Yb = Xb.to(device), Yb.to(device)
                optimizer.zero_grad()

                pred, sparsity_loss = self.model(Xb, self.L_list, self.A_list)

                # Teacher prediction (with safety checks)
                teacher_pred = None
                if teacher_model is not None:
                    try:
                        teacher_model.eval()
                        with torch.no_grad():
                            t_pred, _ = teacher_model(Xb, self.L_list, self.A_list)
                            if t_pred.shape == pred.shape:
                                teacher_pred = t_pred
                    except Exception:
                        teacher_pred = None

                loss, _ = criterion(pred, Yb, teacher_pred, sparsity_loss, prev_pred)

                # FedProx
                if mu > 0:
                    prox = torch.tensor(0.0, device=device)
                    for n, p in self.model.named_parameters():
                        if n in global_params and global_params[n].shape == p.shape:
                            prox = prox + ((p - global_params[n].to(device)) ** 2).sum()
                    loss = loss + (mu / 2) * prox

                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 5.0)
                optimizer.step()

                ep_loss += loss.item() * Xb.size(0)
                n_samples += Xb.size(0)
                prev_pred = pred.detach()

            epoch_losses.append(ep_loss / max(n_samples, 1))

        edge_scores = [es.detach().clone() for es in self.model.sparse_graph.edge_scores]
        return self.model.get_shared_state(), epoch_losses[-1], edge_scores

    def evaluate(self, aqi_scaler):
        self.model.eval()
        preds, trues = [], []
        with torch.no_grad():
            for Xb, Yb in self.test_loader:
                pred, _ = self.model(Xb.to(device), self.L_list, self.A_list)
                preds.append(pred.cpu().numpy()); trues.append(Yb.numpy())
        pred_n = np.concatenate(preds); true_n = np.concatenate(trues)
        mn = aqi_scaler.data_min_[self.city_indices]
        mx = aqi_scaler.data_max_[self.city_indices]
        rng = mx - mn + 1e-8
        pred_r = pred_n * rng + mn; true_r = true_n * rng + mn
        mae = np.mean(np.abs(true_r - pred_r))
        rmse = np.sqrt(np.mean((true_r - pred_r) ** 2))
        mask = np.abs(true_r) > 1e-6
        mape = np.mean(np.abs((true_r[mask]-pred_r[mask])/true_r[mask]))*100 if mask.sum() else 0
        return mae, rmse, mape, pred_r, true_r


# ══════════════════════════════════════════════════════════════════════════════
# TRAINING & EVALUATION
# ══════════════════════════════════════════════════════════════════════════════

def train_centralised(model, train_loader, val_loader, L_list, A_list=None,
                      epochs=100, lr=1e-4, wd=1e-5, patience=20,
                      use_mol=False, verbose=True):
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr*0.01)

    if use_mol:
        criterion = KnowledgeDistillationLoss(beta_distill=0.0, gamma_sparsity=0.1)
    mae_crit = nn.L1Loss()
    best_val=float("inf"); best_state=None; pat=0
    tl_hist, vl_hist = [], []

    for ep in range(1, epochs+1):
        model.train(); tl=0; prev_pred=None
        for Xb, Yb in train_loader:
            Xb, Yb = Xb.to(device), Yb.to(device)
            optimizer.zero_grad()
            pred, sp_loss = model(Xb, L_list, A_list)

            if use_mol:
                loss, _ = criterion(pred, Yb, sparsity_loss=sp_loss, prev_pred=prev_pred)
                prev_pred = pred.detach()
            else:
                loss = mae_crit(pred, Yb)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            tl += loss.item() * Xb.size(0)
        tl /= len(train_loader.dataset); tl_hist.append(tl)
        scheduler.step()

        model.eval(); vl=0
        with torch.no_grad():
            for Xb, Yb in val_loader:
                Xb, Yb = Xb.to(device), Yb.to(device)
                pred, _ = model(Xb, L_list, A_list)
                vl += mae_crit(pred, Yb).item() * Xb.size(0)
        vl /= len(val_loader.dataset); vl_hist.append(vl)

        if vl < best_val:
            best_val=vl; best_state={k:v.clone() for k,v in model.state_dict().items()}; pat=0
        else: pat += 1

        if verbose and (ep%10==0 or ep==1):
            print(f"    Ep {ep:>3d} │ Train: {tl:.4f} │ Val: {vl:.4f} │ Pat: {pat}/{patience}")
        if pat >= patience:
            if verbose: print(f"    Early stop at epoch {ep}")
            break

    if best_state: model.load_state_dict(best_state)
    return model, tl_hist, vl_hist


def evaluate_centralised(model, test_loader, L_list, aqi_scaler, A_list=None):
    model.eval(); preds, trues = [], []
    with torch.no_grad():
        for Xb, Yb in test_loader:
            pred, _ = model(Xb.to(device), L_list, A_list)
            preds.append(pred.cpu().numpy()); trues.append(Yb.numpy())
    pred_n=np.concatenate(preds); true_n=np.concatenate(trues)
    pred_r=aqi_scaler.inverse_transform(pred_n); true_r=aqi_scaler.inverse_transform(true_n)
    mae=np.mean(np.abs(true_r-pred_r)); rmse=np.sqrt(np.mean((true_r-pred_r)**2))
    mask=np.abs(true_r)>1e-6
    mape=np.mean(np.abs((true_r[mask]-pred_r[mask])/true_r[mask]))*100 if mask.sum() else 0
    return mae, rmse, mape, pred_r, true_r


# ══════════════════════════════════════════════════════════════════════════════
# PLOTTING
# ══════════════════════════════════════════════════════════════════════════════

def plot_comparison(results, save="comparison_v3.png"):
    models=list(results.keys()); maes=[results[m]['mae'] for m in models]
    rmses=[results[m]['rmse'] for m in models]
    x=np.arange(len(models)); w=0.3
    fig,(ax1,ax2)=plt.subplots(1,2,figsize=(16,6))
    colors=['#ff9800' if results[m]['type']=='Baseline' else '#2196f3' if 'v1' in m
            else '#4caf50' for m in models]
    ax1.bar(x-w/2,maes,w,label='MAE',color=colors,alpha=0.8,edgecolor='white')
    ax1.bar(x+w/2,rmses,w,label='RMSE',color=colors,alpha=0.5,edgecolor='white')
    ax1.set_xticks(x); ax1.set_xticklabels(models,rotation=35,ha='right',fontsize=9)
    ax1.set_ylabel('Error (AQI)'); ax1.set_title('MAE & RMSE Comparison'); ax1.legend(); ax1.grid(axis='y',alpha=0.3)
    for b in ax1.patches:
        if b.get_height()>0: ax1.text(b.get_x()+b.get_width()/2,b.get_height()+0.3,
                                       f'{b.get_height():.1f}',ha='center',fontsize=7)
    rs=sorted(results.items(),key=lambda x:x[1]['rmse'])
    cols2=['#4caf50' if 'v3' in n or 'FedSGKD' in n else '#2196f3' if 'v1' in n else '#ff9800' for n,_ in rs]
    ax2.barh(range(len(rs)),[r[1]['rmse'] for r in rs],color=cols2,edgecolor='white')
    ax2.set_yticks(range(len(rs))); ax2.set_yticklabels([r[0] for r in rs],fontsize=9)
    ax2.set_xlabel('RMSE'); ax2.set_title('RMSE Ranking (lower=better)'); ax2.grid(axis='x',alpha=0.3)
    for i,(_,m) in enumerate(rs): ax2.text(m['rmse']+0.3,i,f'{m["rmse"]:.2f}',va='center',fontsize=9)
    plt.tight_layout(); plt.savefig(save,dpi=150,bbox_inches='tight'); plt.show()
    print(f"  Saved: {save}")


def plot_sparsity(model, A_list, save="sparsity_v3.png"):
    model.eval()
    stats=model.sparse_graph.get_sparsity_stats(A_list)
    names=["Euclidean","DTW","EDR","FFT","NCD","CID"]
    fig,axes=plt.subplots(2,6,figsize=(22,7))
    with torch.no_grad():
        _, _, masks = model.sparse_graph(A_list, precompute_laplacians(A_list, device))
    for i in range(6):
        im1=axes[0,i].imshow(A_list[i].cpu().numpy(),cmap='YlOrRd',vmin=0,vmax=1)
        axes[0,i].set_title(f'{names[i]}\nDense ({A_list[i].shape[0]**2} edges)',fontsize=9)
        plt.colorbar(im1,ax=axes[0,i],fraction=0.046)
        im2=axes[1,i].imshow(masks[i].cpu().numpy(),cmap='YlOrRd',vmin=0,vmax=1)
        axes[1,i].set_title(f'Sparse (α={stats[i]["alpha"]:.2f})\n{stats[i]["edges_kept"]} edges',fontsize=9)
        plt.colorbar(im2,ax=axes[1,i],fraction=0.046)
    axes[0,0].set_ylabel('Dense',fontsize=11,fontweight='bold')
    axes[1,0].set_ylabel('Sparse',fontsize=11,fontweight='bold')
    plt.suptitle('Sparse Graph Learning — Dense vs Learned Sparse',fontsize=13,fontweight='bold')
    plt.tight_layout(); plt.savefig(save,dpi=150,bbox_inches='tight'); plt.show()
    print(f"  Saved: {save}")


def plot_fed_convergence(history, save="fed_convergence_v3.png"):
    fig,(ax1,ax2)=plt.subplots(1,2,figsize=(14,5))
    ax1.plot(history['round'],history['avg_loss'],'o-',color='#4caf50',markersize=3,lw=1.5)
    ax1.set_xlabel('Round'); ax1.set_ylabel('Avg Loss'); ax1.set_title('FedSGKD Convergence')
    ax1.grid(True,alpha=0.3)
    nc=len(history['per_client_loss'][0])
    for ci in range(nc):
        ax2.plot(history['round'],[r[ci] for r in history['per_client_loss']],'-',label=f'Client {ci}',lw=1.5)
    ax2.set_xlabel('Round'); ax2.set_ylabel('Loss'); ax2.set_title('Per-Client Convergence')
    ax2.legend(); ax2.grid(True,alpha=0.3)
    plt.tight_layout(); plt.savefig(save,dpi=150,bbox_inches='tight'); plt.show()
    print(f"  Saved: {save}")


def plot_predictions(true_r, pred_r, station_names, save="predictions_v3.png", n_plot=4):
    n=min(n_plot,true_r.shape[1])
    fig,axes=plt.subplots(n,1,figsize=(14,3.5*n),sharex=True)
    if n==1: axes=[axes]
    for i in range(n):
        axes[i].plot(true_r[:,i],label='Actual',color='black',lw=2)
        axes[i].plot(pred_r[:,i],label='v3 Predicted',color='#4caf50',lw=1.5,ls='--')
        axes[i].set_ylabel('AQI'); axes[i].set_title(station_names[i])
        axes[i].legend(loc='upper right'); axes[i].grid(True,alpha=0.3)
    axes[-1].set_xlabel('Test Sample')
    plt.suptitle('Fed-MD-STGNN-EN v3 + FedSGKD Predictions',fontsize=13,y=1.01)
    plt.tight_layout(); plt.savefig(save,dpi=150,bbox_inches='tight'); plt.show()
    print(f"  Saved: {save}")


def plot_per_station(true_r, pred_r, station_names, save="per_station_v3.png"):
    N=true_r.shape[1]
    maes=[np.mean(np.abs(true_r[:,i]-pred_r[:,i])) for i in range(N)]
    rmses=[np.sqrt(np.mean((true_r[:,i]-pred_r[:,i])**2)) for i in range(N)]
    x=np.arange(N); w=0.35
    fig,ax=plt.subplots(figsize=(max(12,N*0.8),5))
    ax.bar(x-w/2,maes,w,label='MAE',color='steelblue')
    ax.bar(x+w/2,rmses,w,label='RMSE',color='orangered')
    ax.set_xticks(x); ax.set_xticklabels(station_names,rotation=45,ha='right',fontsize=8)
    ax.set_ylabel('Error (AQI)'); ax.set_title('Per-Station Error')
    ax.legend(); ax.grid(axis='y',alpha=0.3)
    plt.tight_layout(); plt.savefig(save,dpi=150); plt.show()
    print(f"  Saved: {save}")


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    CSV_PATH     = "air_pollution_data.csv"
    TIME_STEPS   = 12
    HIDDEN_DIM   = 32
    NUM_BLOCKS   = 3
    NUM_HOPS     = 3
    ALPHA        = 0.1
    NUM_HEADS    = 4
    DROPOUT      = 0.3
    BATCH_SIZE   = 32
    EPOCHS       = 150
    LR           = 5e-4
    WD           = 1e-5
    PATIENCE     = 25
    TOP_K_RATIO  = 0.4
    TEMPERATURE  = 0.5
    NUM_CLIENTS  = 3
    FED_ROUNDS   = 20
    LOCAL_EPOCHS = 5
    MU_FEDPROX   = 0.01
    BETA_DISTILL = 0.3

    NUM_CLIENTS  = 2       # fewer clients = more data per client
    FED_ROUNDS   = 40      # more rounds for convergence
    LOCAL_EPOCHS = 8       # more local training per round
    MU_FEDPROX   = 0.005   # less aggressive proximal (was over-constraining)
    BETA_DISTILL = 0.15    # less distillation (teacher is weak early on)
    LR           = 3e-4    # slightly lower LR for federated stability
    PATIENCE     = 30      # more patience for centralised models too

    # ── Load Data ────────────────────────────────────────────────────
    print("═" * 70); print("  STEP 1: Loading Data"); print("═" * 70)

    if not os.path.exists(CSV_PATH):
        try:
            from google.colab import files
            uploaded = files.upload(); CSV_PATH = list(uploaded.keys())[0]
        except ImportError:
            raise FileNotFoundError(f"'{CSV_PATH}' not found.")

    X, Y, aqi_scaler, station_names, feature_cols = load_and_preprocess(CSV_PATH, TIME_STEPS)
    N_STATIONS = len(station_names); N_FEAT = len(feature_cols)

    n_total=len(X); n_train=int(0.7*n_total); n_val=int(0.15*n_total)
    train_loader=DataLoader(AQIDataset(X[:n_train],Y[:n_train]),BATCH_SIZE,shuffle=True)
    val_loader=DataLoader(AQIDataset(X[n_train:n_train+n_val],Y[n_train:n_train+n_val]),BATCH_SIZE)
    test_loader=DataLoader(AQIDataset(X[n_train+n_val:],Y[n_train+n_val:]),BATCH_SIZE)
    print(f"  Train: {n_train} | Val: {n_val} | Test: {n_total-n_train-n_val}")

    # ── Build Graphs ─────────────────────────────────────────────────
    print(f"\n{'═'*70}"); print("  STEP 2: Building Graphs"); print("═"*70)
    t0=time.time()
    gb=MultiDistanceGraphBuilder(sigma=1.0,edr_epsilon=0.1)
    A_list=[A.to(device) for A in gb.build(X)]
    L_list=precompute_laplacians(A_list,device)
    print(f"  ✓ Built in {time.time()-t0:.1f}s")

    results={}

    # ── Baselines ────────────────────────────────────────────────────
    print(f"\n{'═'*70}"); print("  STEP 3: Training Baselines"); print("═"*70)

    print(f"\n  ── LSTM ──")
    m=LSTMBaseline(N_FEAT,N_STATIONS).to(device)
    m,_,_=train_centralised(m,train_loader,val_loader,L_list,A_list,EPOCHS,LR,WD,PATIENCE)
    mae,rmse,mape,_,_=evaluate_centralised(m,test_loader,L_list,aqi_scaler,A_list)
    results["LSTM"]={"mae":mae,"rmse":rmse,"mape":mape,"type":"Baseline"}
    print(f"  ✓ LSTM: MAE={mae:.2f}, RMSE={rmse:.2f}")

    print(f"\n  ── GRU ──")
    m=GRUBaseline(N_FEAT,N_STATIONS).to(device)
    m,_,_=train_centralised(m,train_loader,val_loader,L_list,A_list,EPOCHS,LR,WD,PATIENCE)
    mae,rmse,mape,_,_=evaluate_centralised(m,test_loader,L_list,aqi_scaler,A_list)
    results["GRU"]={"mae":mae,"rmse":rmse,"mape":mape,"type":"Baseline"}
    print(f"  ✓ GRU: MAE={mae:.2f}, RMSE={rmse:.2f}")

    print(f"\n  ── GNN (Euclidean) ──")
    m=SingleGraphSTGNN(N_FEAT,N_STATIONS,HIDDEN_DIM,NUM_BLOCKS).to(device)
    m,_,_=train_centralised(m,train_loader,val_loader,L_list,A_list,EPOCHS,LR,WD,PATIENCE)
    mae,rmse,mape,_,_=evaluate_centralised(m,test_loader,L_list,aqi_scaler,A_list)
    results["GNN (Euclidean)"]={"mae":mae,"rmse":rmse,"mape":mape,"type":"Baseline"}
    print(f"  ✓ GNN: MAE={mae:.2f}, RMSE={rmse:.2f}")

    print(f"\n  ── MD-STGNN-EN v1 ──")
    m=MDSTGNN_EN_v1(N_FEAT,N_STATIONS,HIDDEN_DIM,NUM_BLOCKS,NUM_HOPS,ALPHA,6,DROPOUT).to(device)
    m,_,_=train_centralised(m,train_loader,val_loader,L_list,A_list,EPOCHS,LR,WD,PATIENCE)
    mae,rmse,mape,_,_=evaluate_centralised(m,test_loader,L_list,aqi_scaler,A_list)
    results["MD-STGNN-EN v1"]={"mae":mae,"rmse":rmse,"mape":mape,"type":"Centralised"}
    print(f"  ✓ v1: MAE={mae:.2f}, RMSE={rmse:.2f}")

    # ── v3 Centralised ───────────────────────────────────────────────
    print(f"\n{'═'*70}")
    print("  STEP 4: ★ v3 Centralised (Sparse Graphs + MOL)")
    print("═"*70)
    model_v3c=MDSTGNN_EN_v3(N_FEAT,N_STATIONS,HIDDEN_DIM,NUM_BLOCKS,NUM_HOPS,
                             ALPHA,6,DROPOUT,NUM_HEADS,TOP_K_RATIO,TEMPERATURE).to(device)
    params_v3=sum(p.numel() for p in model_v3c.parameters())
    print(f"  v3 params: {params_v3:,}")

    t0=time.time()
    model_v3c,tl_v3,vl_v3=train_centralised(model_v3c,train_loader,val_loader,L_list,A_list,
                                              EPOCHS,LR,WD,PATIENCE,use_mol=True)
    print(f"  Training time: {time.time()-t0:.1f}s")

    mae,rmse,mape,pred_v3c,true_v3c=evaluate_centralised(model_v3c,test_loader,L_list,aqi_scaler,A_list)
    results["v3 Centralised ★"]={"mae":mae,"rmse":rmse,"mape":mape,"type":"Proposed"}
    print(f"  ★ v3 Cent: MAE={mae:.2f}, RMSE={rmse:.2f}, MAPE={mape:.2f}%")

    sp_stats=model_v3c.sparse_graph.get_sparsity_stats(A_list)
    names=["Euclidean","DTW","EDR","FFT","NCD","CID"]
    print(f"\n  Graph Sparsity:")
    for s,n in zip(sp_stats,names):
        print(f"    {n:>12}: {s['density']*100:.1f}% density, {s['edges_kept']}/{s['edges_total']} edges, α={s['alpha']:.3f}")

        # ── Federated Training with FedSGKD (FIXED) ─────────────────────

    # ★ KEY FIX: Use the trained CENTRALISED v3 model as the teacher
    # This is the actual knowledge distillation: global knowledge → local models
    # The centralised model has seen ALL data patterns — perfect teacher
    teacher_global = copy.deepcopy(model_v3c)  # model_v3c is already trained
    teacher_global.eval()

    indices = list(range(N_STATIONS))
    splits = np.array_split(indices, NUM_CLIENTS)
    clients_map = {i: s.tolist() for i, s in enumerate(splits)}

    for ci, idx in clients_map.items():
        print(f"  Client {ci}: {[station_names[i] for i in idx]}")

    clients = []
    for ci, idx in clients_map.items():
        client = FedSGKDClient(ci, idx, X, Y, station_names, N_FEAT, HIDDEN_DIM,
                                NUM_BLOCKS, NUM_HOPS, ALPHA, DROPOUT, NUM_HEADS,
                                TOP_K_RATIO, TEMPERATURE)
        clients.append(client)

    total_train = sum(c.n_train for c in clients)
    cw = [c.n_train / total_train for c in clients]
    server = FedSGKDServer(clients[0].model, cw)

    history = {"round": [], "avg_loss": [], "per_client_loss": []}

    for rnd in range(1, FED_ROUNDS + 1):
        client_states = []; client_losses = []; client_edge_scores = []

        # ★ FIX: Decay beta more slowly — keep teacher influence longer
        beta_decay = BETA_DISTILL * max(0.1, (1 - (rnd - 1) / FED_ROUNDS) ** 0.5)

        for ci, client in enumerate(clients):
            # ★ FIX: Create teacher with SAME local architecture as this client
            # but initialised from the TRAINED centralised model's shared weights
            if rnd >= 1:
                teacher_local = copy.deepcopy(client.model)
                # Load centralised model's weights (the ones that match in shape)
                teacher_local.load_shared_state(teacher_global.get_shared_state())
            else:
                teacher_local = None

            state, loss, edge_scores = client.local_train(
                server.global_state, teacher_local, LOCAL_EPOCHS, LR, WD,
                MU_FEDPROX, beta_decay
            )
            client_states.append(state)
            client_losses.append(loss)
            client_edge_scores.append(edge_scores)

        server.aggregate(client_states, client_edge_scores)

        # ★ FIX: Also update the teacher with federated knowledge every 10 rounds
        if rnd % 10 == 0:
            teacher_global.load_shared_state(server.global_state)

        avg_loss = np.mean(client_losses)
        history['round'].append(rnd)
        history['avg_loss'].append(avg_loss)
        history['per_client_loss'].append(client_losses)

        if rnd % 5 == 0 or rnd == 1:
            cl_str = " | ".join([f"C{i}:{l:.4f}" for i, l in enumerate(client_losses)])
            print(f"  Round {rnd:>3d}/{FED_ROUNDS} │ Avg: {avg_loss:.4f} │ {cl_str} │ β: {beta_decay:.3f}")

    # Load final global weights
    for client in clients:
        client.model.load_shared_state(server.global_state)

    # ── Final Results ────────────────────────────────────────────────
    print(f"\n{'═'*70}"); print("  FINAL RESULTS"); print(f"{'═'*70}")

    print(f"\n  {'Model':<28} {'MAE':>8} {'RMSE':>8} {'MAPE%':>8} {'Type':>14}")
    print(f"  {'─'*72}")
    for name,m in results.items():
        mk="★★" if "FedSGKD" in name else "★ " if "v3" in name else "  "
        print(f"  {mk}{name:<26} {m['mae']:>8.2f} {m['rmse']:>8.2f} {m['mape']:>8.2f} {m['type']:>14}")

    gnn_rmse=results.get("GNN (Euclidean)",{}).get("rmse",0)
    v3c_rmse=results.get("v3 Centralised ★",{}).get("rmse",0)
    fed_rmse=results.get("v3+FedSGKD ★★",{}).get("rmse",0)

    if gnn_rmse>0:
        print(f"\n  RMSE Improvements:")
        if v3c_rmse>0: print(f"    v3 Cent. over GNN: {(gnn_rmse-v3c_rmse)/gnn_rmse*100:.1f}%  ({gnn_rmse:.2f} → {v3c_rmse:.2f})")
        if fed_rmse>0: print(f"    FedSGKD over GNN:  {(gnn_rmse-fed_rmse)/gnn_rmse*100:.1f}%  ({gnn_rmse:.2f} → {fed_rmse:.2f})")

    # ── Plots ────────────────────────────────────────────────────────
    print(f"\n{'═'*70}"); print("  Generating Plots"); print("═"*70)

    plot_comparison(results)
    plot_sparsity(model_v3c, A_list)
    plot_fed_convergence(history)
    plot_predictions(true_v3c, pred_v3c, station_names)
    plot_per_station(true_v3c, pred_v3c, station_names)

    fig,ax=plt.subplots(figsize=(10,5))
    ax.plot(tl_v3,label='Train',lw=1.5); ax.plot(vl_v3,label='Val',lw=1.5)
    ax.set_xlabel('Epoch'); ax.set_ylabel('Loss'); ax.set_title('v3 Training Curves')
    ax.legend(); ax.grid(True,alpha=0.3)
    plt.tight_layout(); plt.savefig('training_v3.png',dpi=150); plt.show()

    print(f"\n  Generated: comparison_v3.png, sparsity_v3.png, fed_convergence_v3.png,")
    print(f"             predictions_v3.png, per_station_v3.png, training_v3.png")
    print(f"\n{'═'*70}"); print("  ✅ Complete!"); print(f"{'═'*70}")


if __name__ == "__main__":
    main()