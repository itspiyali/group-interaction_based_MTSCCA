import torch
from utils3 import g21_norm, l21_norm, l11_norm
import torch.nn.functional as F

# set the device:
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.set_default_device(device)

# seed everything:
SEED = 135
torch.manual_seed(SEED)

def proj_variance(Xc, p, K, groupX, groupX_indices):
	proj_var = torch.zeros(p, p)
	for k in range(K):
		slice_k = slice(groupX_indices[k], groupX_indices[k] + groupX[k])
		Xck = Xc[:, slice_k]
		proj_var[slice_k, slice_k] += Xck.T @ Xck 
		
	return proj_var
	
def do_oversample(X, Y, z, pos_c, seed=SEED):
    """
    Oversample one positive class to match the maximum class count.
    
    Parameters
    ----------
    X : torch.Tensor (N, d1)
        View-1 features
    Y : torch.Tensor (N, d2)
        View-2 features
    z : torch.Tensor (N,)
        Class labels (integer)
    pos_c : int
        Class to oversample
    seed : int
        Random seed
    
    Returns
    -------
    X_new : torch.Tensor
    Y_new : torch.Tensor
    z_new : torch.Tensor
    """

    torch.manual_seed(seed)

    device = X.device

    # Count samples per class
    _, counts = torch.unique(z, return_counts=True)
    max_count = counts.max().item()

    # Indices of positive class
    pos_idx = torch.where(z == pos_c)[0]
    neg_idx = torch.where(z != pos_c)[0]
    pos_count = pos_idx.numel()
    #print(f'pos={pos_count}\nmax={max_count}')

    if pos_count == max_count:
        return X, Y, z  # nothing to do

    # Number of extra samples needed
    num_extra = max_count - pos_count

    # Sample with replacement from positive class indices
    rand_idx = pos_idx[
        torch.randint(
            low=0,
            high=pos_count,
            size=(num_extra,),
            device=device
        )
    ]

    # Append oversampled data
    X_pos = torch.cat([X, X[rand_idx]], dim=0)
    Y_pos = torch.cat([Y, Y[rand_idx]], dim=0)
    z_pos = torch.cat([z, z[rand_idx]], dim=0)
    X_neg = X[neg_idx, :]
    Y_neg = Y[neg_idx, :]

    return X_pos, X_neg, Y_pos, Y_neg, z_pos


    
def unflatten(Bxc_flattened, K, groupX, groupX_indices):
    Bxc_unflattened = torch.zeros(Bxc_flattened.shape[0], K, dtype=torch.float32)

    for k in range(K):
        k_range = slice(groupX_indices[k], groupX_indices[k] + groupX[k])
        Bxc_unflattened[k_range, k] = Bxc_flattened[k_range]

    return Bxc_unflattened


# calculate loss
def calculate_loss(
            X, Y, z, z_onehot, 
            U, V,
            Wx, Wy,
            Lx_tilde, Ly_tilde, 
            Xt_Y, Xt_Z, Yt_Z, Xt_X_full, Yt_Y_full,
            p, q, K, L, C,
            params,
            groupX, groupX_indices,
            groupY, groupY_indices,
            num_elems,
        ):
    lam1, lam2, a1, a2, b1, b2, g1, g2, e1, e2 = params
    loss = 0
    XU = X @ U
    YV = Y @ V
    term1 = 0
    term5 = 0

    for c in range(C):
        XU[:, c] /= torch.norm(XU[:, c], p=2)
        YV[:, c] /= torch.norm(YV[:, c], p=2)
        term1 += (
            - U[:, c] @ Xt_Y[:, :, c] @ V[:, c]
            + (e1 / 2) * Wx[:, c] @ Lx_tilde[:, :, c] @ Wx[:, c]
            + (e2 / 2) * Wy[:, c] @ Ly_tilde[:, :, c] @ Wy[:, c]
            )
        term5 += (lam1 / 2) * (U[:, c].T @ Xt_X_full[:, :, c] @ U[:, c] - 2 * Xt_Z[:, c].T @ U[:, c])+ (lam2 / 2) * (V[:, c].T @ Yt_Y_full[:, :, c] @ V[:, c] - 2 * Yt_Z[:, c].T @ V[:, c])

    term2 = (
        a1 * g21_norm(U, groupX, groupX_indices, K)
        + a2 * g21_norm(V, groupY, groupY_indices, L)
    ) / 2
    term3 = (b1 * l21_norm(U, p) + b2 * l21_norm(V, q)) / 2
    term4 = g1 * l11_norm(U, p) + g2 * l11_norm(V, q)    
        
    loss = term1 + term2 + term3 + term4 
    return loss


# calculate Du0, Dv0:
def calculate_Du0(D, U, K, groupX_indices, groupX, reg):
    for k in range(K):
        k_range = slice(groupX_indices[k], groupX_indices[k] + groupX[k])
        D[k_range, k_range] = torch.eye(groupX[k], dtype=torch.float32) / (
            reg + torch.norm(U[k_range, :], p="fro")
        )


# calculate Du1, Dv1:
def calculate_Du1(D, U, p, reg):
    for i in range(p):
        D[i, i] = 1 / (reg + torch.norm(U[i, :], p=2))


# calculate Du2, Dv2:
def calculate_Du2(D, U, p, C, reg):
    for c in range(C):
        for i in range(p):
            D[i, i, c] = 1 / (reg + torch.abs(U[i, c]))


# calculate Du, Dv
def calculate_Du(D, Wx, p, K, C, groupX, groupX_indices):
    for c in range(C):
        for k in range(K):
            k_range = slice(groupX_indices[k], groupX_indices[k] + groupX[k])
            D[k_range, k_range, c] = Wx[k, c] * torch.eye(groupX[k])
     

def update_B(
    X, z, 
    Bx, Wx, V,
    Du0, Du1,
    Du2, Du,
    Xt_X, Xt_Y, Xt_X_full, Xt_Z,
    params_x, K, C, evals_x,
    groupX, groupX_indices,
    num_elems, reg,
):
    lam1, a1, b1, g1, e1 = params_x
     
    for c in range(C):
        Xc = X[z == c]
        nc = X.shape[0]
        Bxc_flattened = torch.sum(Bx[:, :, c], dim=1)
        
        A = Du[:, :, c] ** 2 @ (
            (a1 * Du0) + (b1 * Du1) 
            + (g1 * Du2[:, :, c])
            + lam1 * Xt_X_full[:, :, c] 
            ) + reg * torch.eye(X.shape[1]) 

        b = Du[:, :, c] @ (
            (Xt_Y[:, :, c] @ V[:, c]) 
            + lam1 * Xt_Z[:, c] 
        ) # O(pq)

        Bxc_flattened = torch.linalg.solve(A, b) # O(p^3)
        Bx[:, :, c] = unflatten(Bxc_flattened, K, groupX, groupX_indices)

        # normalize Bxc
        Xc_Bxc = Xc @ Bx[:, :, c]

        for k in range(K):
            norm_Bxc = torch.norm(Xc_Bxc[:, k], p=2)
            if norm_Bxc == 0:
                norm_Bxc += reg
            Bx[:, k, c] /= norm_Bxc


def update_W(
    X, z, 
    Bx, Wx, U, V, 
    Du0, Du1, Du2, Lx_tilde, 
    Xt_X, Xt_Y, Xt_X_full, Xt_Z,
    params_x, K, C, 
    num_elems, reg=1e-6,
):

    lam1, a1, b1, g1, e1 = params_x
    
    for c in range(C):
        Xc = X[z == c]
        Bxct = torch.transpose(Bx[:, :, c], 0, 1)

        A = (
            e1 * Lx_tilde[:, :, c]  
            + Bxct
            @ ((a1 * Du0) + (b1 * Du1) 
               + (g1 * Du2[:, :, c]) 
               + lam1 * Xt_X_full[:, :, c] # MSE loss
            ) @ Bx[:, :, c] 
        ) # O(p^2)

        b = Bxct @ (
              (Xt_Y[:, :, c] @ V[:, c])
              + (lam1 * Xt_Z[:, c]) # MSE loss
            ) # O(p^2)

        Wx[:, c] = torch.linalg.solve(A, b)

        # normalize Wx
        norm_Wx = torch.norm(Wx[:, c], p="fro")
        if norm_Wx == 0:
            norm_Wx += reg
        Wx[:, c] /= norm_Wx
        

def myModel(
    X, Y, z,
    Bx0, By0,
    Wx0, Wy0,
    infomat, group_info,
    num_elems, params,
    device=device,
):

    # necessary precalculated matrices:
    Xt_X = infomat["Xt_X"]  # (p, p, C)
    Yt_Y = infomat["Yt_Y"]  # (q, q, C)
    Xt_Y = infomat["Xt_Y"]  # (p, q, C)
    Yt_X = infomat["Yt_X"]  # (q, p, C)
    Lx_tilde = infomat["Lx"]  # (K, K, C)
    Ly_tilde = infomat["Ly"]  # (L, L, C)
    Xt_Z = infomat["Xt_Z"] # (p, C)
    Yt_Z = infomat["Yt_Z"] # (q, C)
    Xt_X_full = infomat["Xt_X_full"] # (p, p, C)
    Yt_Y_full = infomat["Yt_Y_full"] # (q, q, C)
    evals_x = infomat["evals_x"]
    evals_y = infomat["evals_y"]
    #Sbx = infomat["Sbx"]  # (p, p, C)
    #Sby = infomat["Sby"]  # (q, q, C)
    
    # group imformation
    groupX, groupY, groupX_indices, groupY_indices = group_info

    C = infomat["num_classes"]
    K = len(groupX)
    L = len(groupY)

    p = X.shape[1]
    q = Y.shape[1]
    n = X.shape[0]

    # hyperparameters:
    lambda1, lambda2, alpha1, alpha2, beta1, beta2, gamma1, gamma2, eta1, eta2 = params
    params_x = lambda1, alpha1, beta1, gamma1, eta1
    params_y = lambda2, alpha2, beta2, gamma2, eta2

    # define lists to store difference values
    diff_U = [1] * C
    diff_V = [1] * C
    losses = []
    diff_U_list = [[] for _ in range(C)]
    diff_V_list = [[] for _ in range(C)]

    # initialize U_old, V_old
    U_old = torch.zeros((p, C), device=device, dtype=torch.float32)  # (p, C)
    V_old = torch.zeros((q, C), device=device, dtype=torch.float32)  # (q, C)

    # initialize Bx, By, Wx, Wy, U, V
    Bx = Bx0.clone().to(device)  # (p, K, C)
    By = By0.clone().to(device)  # (q, L, C)
    Wx = Wx0.clone().to(device)  # (K, C)
    Wy = Wy0.clone().to(device)  # (L, C)
    U = torch.ones(p, C, device=device, dtype=torch.float32)  # (p, C)
    V = torch.ones(q, C, device=device, dtype=torch.float32)  # (q, C)
    z_onehot = F.one_hot(z, num_classes=C).to(torch.float32) # (n, C)
  
    #print(f'num_samples:{num_elems}\nz_onehot={z_onehot}}')

    Du0 = torch.zeros(p, p, dtype=torch.float32)
    Dv0 = torch.zeros(q, q, dtype=torch.float32)
    Du1 = torch.zeros(p, p, dtype=torch.float32)
    Dv1 = torch.zeros(q, q, dtype=torch.float32)
    Du2 = torch.zeros(p, p, C, dtype=torch.float32)
    Dv2 = torch.zeros(q, q, C, dtype=torch.float32)
    Du = torch.zeros(p, p, C, dtype=torch.float32)
    Dv = torch.zeros(q, q, C, dtype=torch.float32)
       
    # set thresholds
    reg = 1e-6
    epsi = 1e-4
    max_iter = 200
    mean_diff_U = 10
    mean_diff_V = 10
    iters = 0

    while (mean_diff_U > epsi) or (mean_diff_V > epsi):
        # if num_iters exceed max_iter, break the while loop, else continue
        if iters >= max_iter:
            break
        else:
            iters += 1

        # calculate mean_diff_U and mean_diff_V
        mean_diff_U = sum(diff_U) / C
        mean_diff_V = sum(diff_V) / C
        
        # calculate Du0, Du1, Du2, Du:
        calculate_Du0(Du0, U, K, groupX_indices, groupX, reg)
        calculate_Du1(Du1, U, p, reg)
        calculate_Du2(Du2, U, p, C, reg)
        calculate_Du(Du, Wx, p, K, C, groupX, groupX_indices)

        # calculate Dv0, Dv1, Dv2, Dv:
        calculate_Du0(Dv0, V, L, groupY_indices, groupY, reg)
        calculate_Du1(Dv1, V, q, reg)
        calculate_Du2(Dv2, V, q, C, reg)
        calculate_Du(Dv, Wy, q, L, C, groupY, groupY_indices)

        # if diff_U > epsi, update Bx and Wx
        if mean_diff_U > epsi:
            U_old = U.clone()

            # update Bx
            update_B(
                     X, z, 
                     Bx, Wx, V,
                     Du0, Du1,
                     Du2, Du,
                     Xt_X, Xt_Y, Xt_X_full, Xt_Z,
                     params_x, K, C, evals_x,
                     groupX, groupX_indices,
                     num_elems, reg,
                    )

            # update Wx
            update_W(
                     X, z, 
                     Bx, Wx, U, V, 
                     Du0, Du1, Du2, Lx_tilde, 
                     Xt_X, Xt_Y, Xt_X_full, Xt_Z,
                     params_x, K, C, 
                     num_elems, reg=1e-6,
                   )

            # calculate U
            for c in range(C):
                U[:, c] = Bx[:, :, c] @ Wx[:, c]

                # calculate diff_U
                diff_U[c] = round(torch.norm(abs(U_old[:, c]) - abs(U[:, c])).item(), 6)
                diff_U_list[c].append(diff_U[c])

        # if diff_V > epsi, update By and Wy
        if mean_diff_V > epsi:
            V_old = V.clone()

            # update By
            update_B(
                     Y, z, 
                     By, Wy, U,
                     Dv0, Dv1,
                     Dv2, Dv,
                     Yt_Y, Yt_X, Yt_Y_full, Yt_Z,
                     params_y, L, C, evals_x,
                     groupY, groupY_indices,
                     num_elems, reg,
                    )

            # update Wy
            update_W(
                     Y, z,
                     By, Wy, V, U, 
                     Dv0, Dv1, Dv2, Ly_tilde, 
                     Yt_Y, Yt_X, Yt_Y_full, Yt_Z,
                     params_y, L, C, 
                     num_elems, reg=1e-6,
                   )

            # calculate V
            for c in range(C):
                V[:, c] = By[:, :, c] @ Wy[:, c]

                # calculate diff_V
                diff_V[c] = round(torch.norm(abs(V_old[:, c]) - abs(V[:, c])).item(), 6)
                diff_V_list[c].append(diff_V[c])

        loss = calculate_loss(
            X, Y, z, z_onehot,
            U, V,
            Wx, Wy,
            Lx_tilde, Ly_tilde, 
            Xt_Y, Xt_Z, Yt_Z, Xt_X_full, Yt_Y_full,
            p, q, K, L, C,
            params,
            groupX, groupX_indices,
            groupY, groupY_indices,
            num_elems,
        )
        print(
            f"iters={iters-1}: loss={loss.item():.6f}\ndiff_U={diff_U}, diff_V={diff_V}"
        )
        losses.append(loss.item())

    return U, V, Bx, By, Wx, Wy, losses, diff_U_list, diff_V_list
