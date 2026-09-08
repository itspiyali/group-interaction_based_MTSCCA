from scipy.io import loadmat, savemat
from sklearn.model_selection import KFold
import sys
import pandas as pd
import torch
from utility import grouped_laplacian
import numpy as np
import torch.nn.functional as F
from model6 import do_oversample

SEED = 135
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.set_default_device(device)


def pca_svd(X, k):
    # X: (n_samples, n_features)

    # Step 1: mean center
    X_centered = X - X.mean(dim=0, keepdim=True)

    # Step 2: SVD
    U, S, Vh = torch.linalg.svd(X_centered, full_matrices=False)

    # Step 3: components
    W = Vh.T[:, :k]   # (d, k)

    # Step 4: projection
    Z = X_centered @ W   # (n, k)

    # Step 5: eigenvalues
    n = X_centered.shape[0]
    lambdas = (S**2) / n

    return Z, W, lambdas[:k]

def get_kfold_dict(
    filename,
    labels,
    n_splits=5,
    shuffle=True,
    random_state=SEED,
):
    kf = KFold(n_splits=n_splits, shuffle=shuffle, random_state=random_state)
    kfold_file = {}
    i = 0

    for train_idx, test_idx in kf.split(labels):
        fold = f"fold-{i}"
        kfold_file[fold] = {
            "train_idx": train_idx,
            "test_idx": test_idx,
        }
        i += 1

    savemat(filename, kfold_file)
    return kfold_file
'''
# perform oversampling
def do_oversample(data, label, pos_c):
    label_c = label == pos_c
    label_notc = label != pos_c
    data_c = data[label_c, :]
    data_notc = data[label_notc, :]
    label_pos = label[label_c]
    label_neg = label[label_notc]
    n_pos = data_c.shape[0]
    n_neg = data_notc.shape[0]
    
    if n_pos < n_neg:
        # oversample positive class
        idx = torch.randint(low=0, high=n_pos, size=(n_neg - n_pos,))
        data_c = torch.cat((data_c, data_c[idx, :]), dim=0)
        label_pos = torch.cat((label_pos, label_pos[idx]), dim=0)
    elif n_pos > n_neg:
        # oversample negative class
        idx = torch.randint(low=0, high=n_neg, size=(n_pos - n_neg,))
        data_notc = torch.cat((data_notc, data_notc[idx, :]), dim=0)
        label_neg = torch.cat((label_neg, label_neg[idx]), dim=0)
    
    return data_c, label_c, data_notc, label_notc
'''

# calculate between-class scatter
def calculate_Sb(Xt_X_full, z, p, C, Sb, X_mean):
    """
    Sb : (p, p) for each fold
    """
    for c in range(C):        
        Xc_mean = torch.mean(Xc, dim=0, keepdim=True) # (p, 1)
        Xnotc_mean = torch.mean(Xnotc, dim=0, keepdim=True) # (p, 1)
        num_elems_c = Xc.shape[0]
        coef_c = 1 / num_elems_c

        Sb[:, :, c] = coef_c * torch.transpose(Xc_mean - X_mean, 0, 1) @ (Xc_mean - X_mean) + (1 - coef_c) * torch.transpose(Xnotc_mean - X_mean, 0, 1) @ (Xnotc_mean - X_mean)
        

def oversample_dual_view(X, Y, z, seed=None):
    """
    Oversample dual-view data so that each class has equal samples.

    Parameters
    ----------
    X : torch.Tensor (N, Dx)
    Y : torch.Tensor (N, Dy)
    z : torch.Tensor (N,)
    seed : int or None

    Returns
    -------
    X_bal : torch.Tensor
    Y_bal : torch.Tensor
    z_bal : torch.Tensor
    """

    if seed is not None:
        torch.manual_seed(seed)

    classes = torch.unique(z)
    device = X.device

    # Count samples per class
    class_counts = torch.stack([(z == c).sum() for c in classes])
    max_count = class_counts.max()

    X_list, Y_list, z_list = [], [], []

    for c in classes:
        idx = torch.where(z == c)[0]

        X_c = X[idx]
        Y_c = Y[idx]
        z_c = z[idx]

        n_c = idx.numel()
        n_to_add = max_count - n_c

        if n_to_add > 0:
            # Sample with replacement
            rand_idx = torch.randint(
                low=0,
                high=n_c,
                size=(n_to_add,),
                device=device
            )

            X_extra = X_c[rand_idx]
            Y_extra = Y_c[rand_idx]
            z_extra = z_c[rand_idx]

            X_c = torch.cat([X_c, X_extra], dim=0)
            Y_c = torch.cat([Y_c, Y_extra], dim=0)
            z_c = torch.cat([z_c, z_extra], dim=0)

        X_list.append(X_c)
        Y_list.append(Y_c)
        z_list.append(z_c)

    X_bal = torch.cat(X_list, dim=0)
    Y_bal = torch.cat(Y_list, dim=0)
    z_bal = torch.cat(z_list, dim=0)

    return X_bal, Y_bal, z_bal

      
       
# prepare group info 
def prepare_group_info(
    data,
    snp_group_file=None,
    fmri_group_filename="../data/voxel_roi3411.csv",
):
        # store group information
    if data in ["synData1", "synData1a", "synData1b"]:
        # diagonal sigma_matrix
        groupX = [20] * 15#[1] * 300#
        groupY = [30] * 15#[1] * 450 #

    elif data == "synData2":
        # block diagonal sigma_matrix
        groupX = [100] * 40
        groupY = [100] * 30

    elif data == "synData3":
        groupX = [40] * 50
        groupY = [60] * 50

    elif data in ["real", "synData4", "gene50_snp50_fmri3411"]:
        # snp_group_csv = pd.read_csv(snp_group_filename) 
        fmri_group_csv = pd.read_csv(fmri_group_filename)
        groupX = [50] * 50  # snp_group_csv["GENE"].value_counts().tolist()
        groupY = fmri_group_csv["ROI"].value_counts().tolist()
        # labels = labels  # to convert the labels from 1,2,..,C to 0,1,..,C-1
        
    elif data in ["gene50_snp100_fmri3411"]:
        # snp_group_csv = pd.read_csv(snp_group_filename) 
        fmri_group_csv = pd.read_csv(fmri_group_filename)
        groupX = [100] * 50  # snp_group_csv["GENE"].value_counts().tolist()
        groupY = fmri_group_csv["ROI"].value_counts().tolist()
        # labels = labels  # to convert the labels from 1,2,..,C to 0,1,..,C-1
        
    elif data in ["gene100_snp50_fmri3411"]:
        # snp_group_csv = pd.read_csv(snp_group_filename) 
        fmri_group_csv = pd.read_csv(fmri_group_filename)
        groupX = [50] * 100  # snp_group_csv["GENE"].value_counts().tolist()
        groupY = fmri_group_csv["ROI"].value_counts().tolist()
        # labels = labels  # to convert the labels from 1,2,..,C to 0,1,..,C-1
        
    elif data in ["gene100_snp100_fmri3411"]:
        # snp_group_csv = pd.read_csv(snp_group_filename) 
        fmri_group_csv = pd.read_csv(fmri_group_filename)
        groupX = [100] * 100  # snp_group_csv["GENE"].value_counts().tolist()
        groupY = fmri_group_csv["ROI"].value_counts().tolist()
        # labels = labels  # to convert the labels from 1,2,..,C to 0,1,..,C-1
    
    elif data in ["gene150_snp50_fmri3411"]:
        # snp_group_csv = pd.read_csv(snp_group_filename) 
        fmri_group_csv = pd.read_csv(fmri_group_filename)
        groupX = [150] * 50  # snp_group_csv["GENE"].value_counts().tolist()
        groupY = fmri_group_csv["ROI"].value_counts().tolist()
        # labels = labels  # to convert the labels from 1,2,..,C to 0,1,..,C-1

    else:
        groupX = [20] * 15
        groupY = [30] * 15

    K = len(groupX)
    L = len(groupY)

    print(f"K={K}, L={L}")
    
    groupX_indices = []
    groupY_indices = []
    ksum = 0
    lsum = 0
    for k in range(K):
        groupX_indices.append(ksum)
        ksum += groupX[k]
    for l in range(L):
        groupY_indices.append(lsum)
        lsum += groupY[l]
        
    return groupX, groupY, groupX_indices, groupY_indices

    
# data preparation:
def prepare_data(
    X,
    Y,
    labels,
    groupX,
    groupY,
):
    """
    params:
    -------
    X (numpy array): snp data of shape (n, p)
    Y (numpy array): fmri data of shape (n, q)
    labels (numpy array): labels (0,1,...,C-1) of shape (n, 1)

    matfile structure
    |
    |-----X_test : (n_test, p)
    |-----Y_test : (n_test, q)
    |-----labels_test : (n_test, )
    |-----X_train_classwise [X (SNPs) standardized with mean 0, std 1, arranged classwise] : (n_train, p)
    |-----Y_train_classwise [Y (fMRIs) standardized with mean 0, std 1, arranged classwise] : (n_train, q)
    |-----labels_train_classwise [labels as 0,1,..,C-1, arranged classwise] :(n_train, )
    |-----Xt_X [for the train data] : (p, p, C)
    |-----Yt_Y [for the train data] : (q, q, C)
    |-----Xt_Y  : (p, q, C)
    |-----Yt_X  : (q, p, C)
    |-----Lx : (K, K, C)
    |-----Ly : (L, L, C)
    |-----data : "real", "DS-A1", "DS-A2"
    |-----num_classes : (scalar C)
    """
    #X, Y, labels = oversample_dual_view(X, Y, labels, seed=SEED)
    print(X.shape, Y.shape, labels.shape)

    p = X.shape[1]
    q = Y.shape[1]
    C = len(torch.unique(labels))
    K = len(groupX)
    L = len(groupY)
    
    num_folds = 5
    Xt_X = torch.zeros((p, p, C), dtype=torch.float32)
    Yt_Y = torch.zeros((q, q, C), dtype=torch.float32)
    Xt_Y = torch.zeros((p, q, C), dtype=torch.float32)
    Yt_X = torch.zeros((q, p, C), dtype=torch.float32)
    Xt_X_full = torch.zeros(p, p, C, dtype=torch.float32)
    Yt_Y_full = torch.zeros(q, q, C, dtype=torch.float32)
    Xt_Y_full = torch.zeros(p, q, C, dtype=torch.float32)
    Xt_Z = torch.zeros(p, C, dtype=torch.float32)
    Yt_Z = torch.zeros(q, C, dtype=torch.float32)
    Lx = torch.zeros((K, K, C), dtype=torch.float32) 
    Ly = torch.zeros((L, L, C), dtype=torch.float32) 
    Sbx = torch.zeros((p, p, C), dtype=torch.float32)
    Sby = torch.zeros((q, q, C), dtype=torch.float32)
    evals_x = torch.zeros((K, C), dtype=torch.float32)
    evals_y = torch.zeros((L, C), dtype=torch.float32)
    
    X_mean = torch.mean(X, dim=0, keepdim=True)
    Y_mean = torch.mean(Y, dim=0, keepdim=True)
    z = labels
    z_onehot = F.one_hot(z, num_classes=C).to(torch.float32)
    
    for c in range(C):
        X_oversampled, X_neg, Y_oversampled, Y_neg, z_oversampled = do_oversample(X, Y, z_onehot[:, c], 1)   
        X_oversampled -= torch.mean(X_oversampled, dim=0, keepdim=True)
        Y_oversampled -= torch.mean(Y_oversampled, dim=0, keepdim=True)
        norm_U = torch.std(X_oversampled, dim=0, keepdim=True) #torch.norm(X_oversampled @ U[:, c])
        #print(f'norm_U={norm_U.shape}\n{X_oversampled.shape}')
        X_oversampled /= (norm_U + 1e-8)
        norm_V = torch.std(Y_oversampled, dim=0, keepdim=True) #torch.norm(Y_oversampled @ V[:, c])
        Y_oversampled /= (norm_V + 1e-8)
            
        Xt_X_full[:, :, c] = (X_oversampled.T @ X_oversampled) / C##/ K#
        Yt_Y_full[:, :, c] = (Y_oversampled.T @ Y_oversampled) / C##/ L#
        Xt_Y_full[:, :, c] = (X_oversampled.T @ Y_oversampled) #/ (np.sqrt(K) * np.sqrt(L))#
        
        #Xt_X[:, :, c] = Xt_X_full[:, :, c]
        #Xt_Y[:, :, c] = X_oversampled.T @ Y_oversampled
        #Yt_X[:, :, c] = Y_oversampled.T @ X_oversampled
        #Yt_Y[:, :, c] = Yt_Y_full[:, :, c]
        Xt_Z[:, c] = (X_oversampled.T @ z_oversampled) / np.sqrt(C)##/ np.sqrt(K)#
        Yt_Z[:, c] = (Y_oversampled.T @ z_oversampled) / np.sqrt(C)##/ np.sqrt(L)#
        #Lx[:, :, c] = grouped_laplacian(X_oversampled, groupX)  # (p, p, C)
        #Ly[:, :, c] = grouped_laplacian(Y_oversampled, groupY)  # (q, q, C)
        print(f"Lx.shape={Lx[:, :, c].shape}\nLy.shape={Ly[:, :, c].shape}")
                          
    # between-class scatters:
    #calculate_Sb(Xt_X_full, labels, p, C, Sbx, X_mean)
    #calculate_Sb(Yt_Y_full, labels, q, C, Sby, Y_mean)
        
    for c in range(C):
        label_c_mask = labels == c
        Xc = X[label_c_mask, :]
        Yc = Y[label_c_mask, :] 
        idx_x = 0
        idx_y = 0
        for k in range(K):
            _, _, eval_x = pca_svd(Xc[:, idx_x : idx_x + groupX[k]], 1)
            evals_x[k, c] = eval_x[0]
            idx_x += groupX[k]
            
        for l in range(L):
            _, _, eval_y = pca_svd(Yc[:, idx_y : idx_y + groupY[l]], 1)
            evals_y[l, c] = eval_y[0]
            idx_y += groupY[l]
           
        Xct = Xc.T
        Yct = Yc.T
        Xt_X[:, :, c] = Xct @ Xc
        Yt_Y[:, :, c] = Yct @ Yc
        Xt_Y[:, :, c] = Xct @ Yc
        Yt_X[:, :, c] = Yct @ Xc
            
        print(f"Xt_X[{c}].shape={Xt_X[:,:,c].shape}\nYt_Y[{c}].shape={Yt_Y[:, :,c].shape}\nXt_Y[{c}].shape={Xt_Y[:, :,c].shape}\nYt_X[{c}].shape={Yt_X[:, :,c].shape}")
            
        # grouped Laplacians:
        Lx[:, :, c] = grouped_laplacian(X, groupX, _abs=True)  # (p, p, C) 
        Ly[:, :, c] = grouped_laplacian(Y, groupY, _abs=True)  # (q, q, C) 
        print(f"Lx.shape={Lx[:, :, c].shape}\nLy.shape={Ly[:, :, c].shape}")
        #print(f"Sbx.shape={Sbx.shape}\nSby.shape={Sby.shape}")
        
    # define a dictionary to store all the data
    infomat_dict = {
        "Xt_X": Xt_X,
        "Yt_Y": Yt_Y,
        "Xt_Y": Xt_Y,
        "Yt_X": Yt_X,
        "Xt_X_full": Xt_X_full,
        "Yt_Y_full": Yt_Y_full,
        "Xt_Y_full": Xt_Y_full,
        "Xt_Z": Xt_Z,
        "Yt_Z": Yt_Z,
        "Lx": Lx,
        "Ly": Ly,
        "Sbx": Sbx,
        "Sby": Sby,
        "num_classes": int(C),
        "evals_x": evals_x,
        "evals_y": evals_y, 
    }

    return infomat_dict

