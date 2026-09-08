import torch
import numpy as np

# from scipy.io import savemat
import os
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import seaborn as sns

# set the device:
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.set_default_device(device)

# get topk biomarkers from each modality and concatenate them into a single feature vector:
def topk_biomarkers(Bxc, Wxc, Byc, Wyc, num_groupX=5, feature_per_groupX=5, num_groupY=5, feature_per_groupY=5, device=device):
    _, Wxc_idx = torch.topk(Wxc, num_groupX, dim=0)
    Wxc_idx = Wxc_idx.to(device)

    Bxc_topk = Bxc[:, Wxc_idx]
    # select topk features from each column of Bxc
    _, Bxc_idx = torch.topk(Bxc_topk, dim=0, k=feature_per_groupX)
    # convert all the selected features into one array
    Bxc_idx = Bxc_idx.reshape(-1)

    _, Wyc_idx = torch.topk(Wyc, num_groupY, dim=0)
    Wyc_idx = Wyc_idx.to(device)

    Byc_topk = Byc[:, Wyc_idx]
    # select topk features from each column of Byc
    _, Byc_idx = torch.topk(Byc_topk, dim=0, k=feature_per_groupY)
    # convert all the selected features into one array
    Byc_idx = Byc_idx.reshape(-1)
    return Bxc_idx, Byc_idx

def cross_corr(u, v, eps=1e-6):
    """
    Pearson correlation between two vectors.

    u: (p,) or (p,1)
    v: (p,) or (p,1)
    returns: scalar
    """
    u = u.view(-1)
    v = v.view(-1)

    n = u.numel()
    if n <= 1:
        return torch.tensor(0.0, device=u.device)

    u_mean = u.mean()
    v_mean = v.mean()

    u_std = u.std(unbiased=True).clamp_min(eps)
    v_std = v.std(unbiased=True).clamp_min(eps)

    u_norm = u / u_std #(u - u_mean) / u_std
    v_norm = v / v_std #(v - v_mean) / v_std

    return (torch.dot(u_norm, v_norm) / (n - 1)).item()
    

# Binarize the classes (e.g., class 3 vs rest)
def binarize_labels(y, positive_class):
    return np.where(y == positive_class, 1, 0)


def grouped_adjacency(X, group, _abs=True):
    M = len(group)
    X_tilde = torch.zeros((X.shape[0], M), dtype=torch.float64)
    idx = 0
    for m in range(M):
        mk = group[m]
        X_tilde[:, m] = torch.mean(X[:, idx : idx + mk], dim=1)
        idx += mk

    if _abs:
        return torch.abs(X_tilde.T @ X_tilde)
    else:
        return X_tilde.T @ X_tilde 


def grouped_laplacian(X, group, _abs=True):
    adj_X = grouped_adjacency(X, group, _abs)
    deg = torch.sum(adj_X, dim=1)
    # print(sum(group), deg)
    return torch.diag(deg) - adj_X

def lap(X, _abs=True):
    adj_X = abs(X.T @ X)
    deg = torch.sum(adj_X, dim=1)
    return torch.diag(deg) - adj_X

def g21_norm(U, groupX, groupX_indices, K):
    norm_val = 0

    for i in range(K):
        norm_val += torch.norm(
            U[groupX_indices[i] : groupX_indices[i] + groupX[i], :], p="fro"
        )
    return norm_val


def l21_norm(U, p):
    norm_val = 0

    for i in range(p):
        norm_val += torch.norm(U[i, :], p=2)
    return norm_val


def l11_norm(U, p):
    norm_val = 0

    for i in range(p):
        norm_val += torch.norm(U[i, :], p=1)
    return norm_val


def loss_fn2(
    CCC,
    Sbx_c,
    Sby_c,
    Lx_c,
    Ly_c,
    Wxc,
    Wyc,
    U,
    V,
    c,
    K,
    L,
    params,
    groupX,
    groupX_indices,
    groupY,
    groupY_indices,
):
    lambda1, lambda2, alpha1, alpha2, beta1, beta2, gamma1, gamma2, eta1, eta2, _ = (
        params
    )
    p = U.shape[0]
    q = V.shape[0]

    l1 = -CCC
    l2 = -(lambda1 / 2) * U[:, c] @ Sbx_c @ U[:, c]
    l3 = -(lambda2 / 2) * V[:, c] @ Sby_c @ V[:, c]
    l4 = (alpha1 / 2) * g21_norm(U, groupX, groupX_indices, K)
    l5 = (alpha2 / 2) * g21_norm(V, groupY, groupY_indices, L)
    l6 = (beta1 / 2) * l21_norm(U, p)
    l7 = (beta2 / 2) * l21_norm(V, q)
    l8 = (gamma1 / 2) * l11_norm(U, p)
    l9 = (gamma2 / 2) * l11_norm(V, q)
    l10 = (eta1 / 2) * torch.abs(Wxc) @ Lx_c @ torch.abs(Wxc)
    l11 = (eta2 / 2) * torch.abs(Wyc) @ Ly_c @ torch.abs(Wyc)

    return l1 + l2 + l3 + l4 + l5 + l6 + l7 + l8 + l9 + l10 + l11


# plot the biomarkers selected:
def plot_all_weights(
    C,
    vectors,
    title,
    output_filename,
    dataset_name,
    model_name=None,
    params=None,
):
    yticklabels = [f"c{i+1}" for i in range(C)]

    # Create the heatmap
    plt.figure(figsize=(6, C * 0.6))  # adjust height automatically with C
    sns.heatmap(vectors, cmap="YlGnBu", cbar=True, yticklabels=yticklabels)

    plt.title(title)
    plt.xlabel("Feature Index")
    plt.ylabel("classes")
    plt.tight_layout()
        
    plot_filepath = f"./plots/{model_name}/heatmaps/{dataset_name}/{params}/{output_filename}.png"

    os.makedirs(f"./plots/{model_name}/heatmaps/{dataset_name}/{params}", exist_ok=True)

    # Save as PNG
    plt.savefig(plot_filepath, dpi=300)

    plt.close()


def merge_pngs(vec, model_name, dataset, params):
    img1 = Image.open(
        f"./plots/{model_name}/heatmaps/{dataset}/{params}/avg_{vec}_{model_name}_{dataset}_heatmap_{params}.png"
    )
    img2 = Image.open(
        f"./plots/{model_name}/heatmaps/{dataset}/{params}/orig_{vec}_{dataset}_heatmap.png"
    )

    # Determine target width (use smaller one)
    target_width = min(img1.width, img2.width)
    img1_new = img1.resize((target_width, int(img1.height * target_width / img1.width)))
    img2_new = img2.resize((target_width, int(img2.height * target_width / img2.width)))

    # Create new combined image
    merged_height = img1_new.height + img2_new.height
    merged_img = Image.new("RGBA", (target_width, merged_height))
    merged_img.paste(img1_new, (0, 0))
    merged_img.paste(img2_new, (0, img1_new.height))

    merged_img.save(
        f"./plots/{model_name}/heatmaps/{dataset}/{params}/merged_{vec}_{model_name}_{dataset}_{params}.png"
    )
    print(
        f"Saved as ./plots/{model_name}/heatmaps/{dataset}/{params}/merged_{vec}_{model_name}_{dataset}_{params}.png"
    )
    
    
def plot(values, output_filepath, title):
    """
    Plots a list of values versus iteration number and saves the plot as PNG and JPG.

    Args:
        values (list or iterable of numbers): Values to plot.
        filename_prefix (str): Prefix for the saved image files (default: "val_per_iter").
    """
    # Generate iteration indices
    iterations = list(range(1, len(values) + 1))

    # Create the plot
    plt.figure(figsize=(8, 5))
    plt.plot(
        iterations,
        values,
        marker="o",
        linestyle="-",
        color="blue",
        markersize=2,
        linewidth=0.8,
    )
    plt.title(title)
    plt.xlabel("Iterations")
    plt.ylabel("value")
    plt.grid(True)

    # Save the plot as PNG and JPG
    plt.savefig(f"{output_filepath}.png", dpi=150)
    plt.close()  # Close the figure to free memory

