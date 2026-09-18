import os
from scipy.io import loadmat, savemat
import sys
import numpy as np
import torch
import csv
import pandas as pd
from time import time
from utils3 import (
    binarize_labels,
    plot_all_weights,
    merge_pngs,
    cross_corr,
    plot,
    topk_biomarkers,
)
from time import time
from sklearn.utils import resample
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)
from data_prep4 import get_kfold_dict, prepare_data, prepare_group_info
import gc
from itertools import product

# set the device:
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.set_default_device(device)
###
# seed everything:
SEED = 135
torch.manual_seed(SEED)
np.random.seed(SEED)

# Use it as : python param_tune.py <dataset> <model_name>

# ---------------
# load the data:
# ---------------
# define paths
data_folder = "../data"
result_folder = "./results/"
os.makedirs(result_folder, exist_ok=True)
    
# dataset
dataset = sys.argv[1]

if dataset in ["synData1", "synData1a", "synData1b"]:
    kfold_filename = "kfold_file150.mat"

elif dataset in ["synData2"]:
    kfold_filename = "kfold_file150.mat"

elif dataset in ["synData3"]:
    kfold_filename = "kfold_file150.mat"

elif dataset[:4] == "gene":
    kfold_filename = "sankar_da_kfold.mat"

elif dataset in ["synData4"]:
    kfold_filename = "kfold_file200.mat"

num_folds = 5
kfold_file = loadmat(f"{data_folder}/{kfold_filename}")
data = loadmat(f"{data_folder}/{dataset}.mat")

X = data["snp"]
Y = data["fmri"]
try:
    label = data["label"].flatten()
except:
    label = data["labels"].flatten()

# to convert the labels from 1,..,C into 0,..,C-1
if 0 not in label:
    label = label - 1
print(label)

p = X.shape[1]
q = Y.shape[1]
C = len(np.unique(label))

model_name = sys.argv[2]
if model_name == 'model5':
    from model5 import myModel
elif model_name in ['model4', 'model4_no_SGN']:
    from model4 import myModel
elif model_name in ['model6']:
    from model6 import myModel
elif model_name == 'model2':
    from model2 import myModel
    
# normalize the data
X_mean = np.mean(X, axis=0)
Y_mean = np.mean(Y, axis=0)
X_std = np.std(X, axis=0)
Y_std = np.std(Y, axis=0)
x_idx = np.where(X_std == 0)[0]
X_std[x_idx] += 1e-6
y_idx = np.where(Y_std == 0)[0]
Y_std[y_idx] += 1e-6

X = (X - X_mean) / X_std
Y = (Y - Y_mean) / Y_std
label = torch.tensor(label)

X = torch.tensor(X, dtype=torch.float32)
Y = torch.tensor(Y, dtype=torch.float32)

# get prepared group info
groupX, groupY, groupX_indices, groupY_indices = prepare_group_info(
    dataset
)  # input the dataset_name
group_info = [groupX, groupY, groupX_indices, groupY_indices]

K = len(groupX)
L = len(groupY)

# initialize trainable parameters:
Bx_init = torch.zeros(p, K, C, dtype=torch.float32)
By_init = torch.zeros(q, L, C, dtype=torch.float32)
Wx_init = torch.ones(K, C, dtype=torch.float32)
Wy_init = torch.ones(L, C, dtype=torch.float32)

# filling the diagonal blocks of Bx and By with 1's
for i in range(K):
    Bx_init[groupX_indices[i] : groupX_indices[i] + groupX[i], i, :] = 1

for j in range(L):
    By_init[groupY_indices[j] : groupY_indices[j] + groupY[j], j, :] = 1

all_corr = torch.zeros(
    (C, num_folds), dtype=torch.float32
)  # (num_folds, C) [stored in cpu]
all_time = torch.zeros(num_folds, dtype=torch.float32)
all_train_acc = np.zeros(
    (C, num_folds), dtype=np.float32
)
all_test_acc = np.zeros(
    (C, num_folds), dtype=np.float32
)
all_prec = np.zeros(
    (C, num_folds), dtype=np.float32
)
all_rec = np.zeros(
    (C, num_folds), dtype=np.float32
)
all_f1 = np.zeros(
    (C, num_folds), dtype=np.float32
)

train_corr = torch.zeros(C, num_folds, dtype=torch.float32)  # (C, num_folds)
test_corr = torch.zeros(C, num_folds, dtype=torch.float32)  # (C, num_folds)
avg_train_corr = torch.zeros(C, dtype=torch.float32)  # C
std_train_corr = torch.zeros(C, dtype=torch.float32)  # C
avg_test_corr = torch.zeros(C, dtype=torch.float32)  # C
std_test_corr = torch.zeros(C, dtype=torch.float32)  # C
num_elems = torch.zeros(C, dtype=torch.float32)

# store results in a file:
os.makedirs(f"{result_folder}/{dataset}", exist_ok=True)
corr_filename = f"{result_folder}/{model_name}/{dataset}/avg_CCC_{dataset}_optim_model6_new2_UV.csv"
train_corr_headers = []
test_corr_headers = []
train_acc_headers = []
test_acc_headers = []
prec_headers = []
rec_headers = []
f1_headers = []

for c in range(C):
    train_corr_headers += [f"train_corr{c}", f"train_std{c}"]
    test_corr_headers += [f"test_corr{c}", f"test_std{c}"]
    train_acc_headers += [f"train_acc{c}", f"train_acc_std{c}"]
    test_acc_headers += [f"test_acc{c}", f"test_acc_std{c}"]
    prec_headers += [f"prec{c}", f"std_prec{c}"]
    rec_headers += [f"rec{c}", f"std_rec{c}"]
    f1_headers += [f"f1-score{c}", f"std_f1-score{c}"]

headers = (
    [
        "lambda1",
        "lambda2",
        "alpha1",
        "alpha2",
        "beta1",
        "beta2",
        "gamma1",
        "gamma2",
        "eta1",
        "eta2",
    ]
    + train_corr_headers
    + ["mean_train_CCC", "std_train_CCC"]
    + test_corr_headers
    + ["mean_test_CCC", "std_test_CCC"]
    + train_acc_headers
    + ["mean_train_acc"]
    + test_acc_headers
    + ["mean_test_acc"]
    + prec_headers
    + ["mean_prec"]
    + rec_headers 
    + ["mean_rec"]
    +f1_headers
    + ["mean_f1_score", "time_taken"]
)

if not os.path.exists(corr_filename):
    with open(corr_filename, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(headers)


# define the range of the hyperparameters
lam_val = [0.01, 0.1, 1]
alpha_val = [1000, 200]
beta_val = [1, 10, 100]
gamma_val = [1e-1, 1]
eta_val = [0.1, 0.2]
topk = 10
# define the range of the hyperparameters

# lambda_1, lambda_2, gamma_1, gamma_2, beta
vals = list(product(lam_val, alpha_val, beta_val, gamma_val, eta_val, eta_val))

for l, a, b, g, e1, e2 in vals:
    lambda1 = l
    lambda2 = l
    eta1 = e1
    eta2 = e2
    alpha1 = a
    alpha2 = a
    beta1 = b
    beta2 = b
    gamma1 = g
    gamma2 = g
    
    params = [
        lambda1,
        lambda2,
        alpha1,
        alpha2,
        beta1,
        beta2,
        gamma1,
        gamma2,
        eta1,
        eta2,
    ]
    print(f"dataset: {dataset}")
    print(f"\nkfold CCC report for {params}:\n------------------------------------------------------")
    all_Ux = torch.zeros((p, C, num_folds), dtype=torch.float32)
    all_Uy = torch.zeros((q, C, num_folds), dtype=torch.float32)
    for fold in range(num_folds):
        print(f"\nfold_{fold}:")
        print("--------------")
        kfold_info = kfold_file[f"fold-{fold}"].item()
        train_idx = kfold_info[0][0]
        test_idx = kfold_info[1][0]

        X_train = X[train_idx]
        Y_train = Y[train_idx]
        label_train = label[train_idx]

        X_test = X[test_idx]
        Y_test = Y[test_idx]
        label_test = label[test_idx]

        # calculate number of elements from each class
        for c in range(C):
            num_elems[c] = X_train.shape[0]

        # prepare the data in the required format
        infomat = prepare_data(
            X_train,
            Y_train,
            label_train,
            groupX,
            groupY,
        )

        # obtain u1,...,uC and v1,...,vC even though all are same:
        start_time = time()
        U_new, V_new, _, _, _, _, losses, diff_U_list, diff_V_list = myModel(
            X_train,
            Y_train,
            label_train,
            Bx_init,
            By_init,
            Wx_init,
            Wy_init,
            infomat,
            group_info,
            num_elems,
            params,
            device=device,
        )
        end_time = time()
        time_taken = end_time - start_time
        all_time[fold] = time_taken
        all_Ux[:, :, fold] = U_new
        all_Uy[:, :, fold] = V_new

        for c in range(C):
            # taking classwise correlations for param tuning
            X_proj_train = X_train @ U_new[:, c]
            Y_proj_train = Y_train @ V_new[:, c]

            X_proj_test = X_test @ U_new[:, c]
            Y_proj_test = Y_test @ V_new[:, c]
            train_corr[c, fold] = abs(
                torch.corrcoef(torch.vstack([X_proj_train, Y_proj_train]))
            )[0, 1].item()
            test_corr[c, fold] = abs(
                torch.corrcoef(torch.vstack([X_proj_test, Y_proj_test]))
            )[0, 1].item()

    # calculate the avg corr across all folds:
    for c in range(C):
        avg_train_corr[c] = torch.mean(abs(train_corr[c, :]))
        std_train_corr[c] = torch.std(abs(train_corr[c, :]))
        avg_test_corr[c] = torch.mean(abs(test_corr[c, :]))
        std_test_corr[c] = torch.std(abs(test_corr[c, :]))

    mean_train_corr = torch.mean(avg_train_corr)
    mean_train_std = torch.mean(std_train_corr)
    mean_test_corr = torch.mean(avg_test_corr)
    mean_test_std = torch.mean(std_test_corr)
    mean_time = torch.mean(all_time)
    avg_Ux = torch.mean(all_Ux, dim=-1)
    avg_Uy = torch.mean(all_Uy, dim=-1)
    
    print("\nClassification report:")
    print("-----------------------")

    # kfold classification results:
    for fold in range(num_folds):

        print(f"\nfold-{fold}:\n------------------", file=sys.stderr, flush=True)

        kfold_info = kfold_file[f"fold-{fold}"].item()
        train_idx = kfold_info[0][0]
        test_idx = kfold_info[1][0]

        X_train = X[train_idx].cpu().numpy()
        Y_train = Y[train_idx].cpu().numpy()
        label_train = label[train_idx].cpu().numpy()

        X_test = X[test_idx].cpu().numpy()
        Y_test = Y[test_idx].cpu().numpy()
        label_test = label[test_idx].cpu().numpy()

        for c in range(C):
            # top-k indices
            X_idx = torch.topk(torch.abs(avg_Ux[:, c]), k=topk).indices.cpu().numpy()
            Y_idx = torch.topk(torch.abs(avg_Uy[:, c]), k=topk).indices.cpu().numpy()
            #X_idx, Y_idx = topk_biomarkers(avg_Bx[:, :, c], avg_Wx[:, c], avg_By[:, :, c], avg_Wy[:, c], num_groupX=5, feature_per_groupX=2, num_groupY=5, feature_per_groupY=2,device=device)
            #X_idx = X_idx.cpu().numpy()
            #Y_idx = Y_idx.cpu().numpy()

            # use numpy hstack
            XY_train = np.hstack((X_train[:, X_idx], Y_train[:, Y_idx]))
            XY_test = np.hstack((X_test[:, X_idx], Y_test[:, Y_idx]))

            label_train = label_train.ravel()
            label_test = label_test.ravel()

            # binary labels for one-vs-all
            label_train_bin = binarize_labels(label_train, positive_class=c).ravel()
            label_test_bin = binarize_labels(label_test, positive_class=c).ravel()

            # skip if only one class
            if label_train_bin.min() == label_train_bin.max():
                print(
                    f"Skipping class {c} in fold-{fold}: only one class present.",
                    file=sys.stderr,
                    flush=True,
                )
                continue

            # separate positive / negative
            pos_mask = label_train_bin == 1
            neg_mask = label_train_bin == 0

            XZ_pos, label_pos = XY_train[pos_mask], label_train_bin[pos_mask]
            XZ_neg, label_neg = XY_train[neg_mask], label_train_bin[neg_mask]

            # oversampling
            if len(label_pos) < len(label_neg):
                XZ_pos, label_pos = resample(
                XZ_pos,
                label_pos,
                replace=True,
                n_samples=len(label_neg),
                random_state=SEED,
            )
            else:
                XZ_neg, label_neg = resample(
                XZ_neg,
                label_neg,
                replace=True,
                n_samples=len(label_pos),
                random_state=SEED,
            )

            XY_train_bal = np.vstack((XZ_pos, XZ_neg))
            label_train_bal = np.hstack((label_pos, label_neg))

            # SVM classifier
            clf = make_pipeline(StandardScaler(), SVC(kernel="rbf", random_state=SEED))

            clf.fit(XY_train_bal, label_train_bal)

            # predictions
            label_train_pred = clf.predict(XY_train)
            label_pred = clf.predict(XY_test)

            # store metrics
            all_train_acc[c, fold] = accuracy_score(label_train_bin, label_train_pred)
            all_test_acc[c, fold] = accuracy_score(label_test_bin, label_pred)
            all_prec[c, fold] = precision_score(label_test_bin, label_pred, zero_division=0)
            all_rec[c, fold] = recall_score(label_test_bin, label_pred, zero_division=0)
            all_f1[c, fold] = f1_score(label_test_bin, label_pred, zero_division=0)
    
    train_acc = np.mean(all_train_acc, axis=1)
    std_train_acc = np.std(all_train_acc, axis=1)
    test_acc = np.mean(all_test_acc, axis=1)
    std_test_acc = np.std(all_test_acc, axis=1)
    prec = np.mean(all_prec, axis=1)
    std_prec = np.std(all_prec, axis=1)
    rec = np.mean(all_rec, axis=1)
    std_rec = np.std(all_rec, axis=1)
    f1 = np.mean(all_f1, axis=1)
    std_f1 = np.std(all_f1, axis=1)
    
    avg_train_acc = np.mean(train_acc)
    avg_test_acc = np.mean(test_acc)
    avg_prec = np.mean(prec)
    avg_rec = np.mean(rec)
    avg_f1 = np.mean(f1)

    row = (
        [lambda1, lambda2, alpha1, alpha2, beta1, beta2, gamma1, gamma2, eta1, eta2]
        + [
            v
            for c in range(C)
            for v in (avg_train_corr[c].item(), std_train_corr[c].item())
        ]
        + [mean_train_corr.item(), mean_train_std.item()]
        + [
            v
            for c in range(C)
            for v in (avg_test_corr[c].item(), std_test_corr[c].item())
        ]
        + [mean_test_corr.item(), mean_test_std.item()]
        + [ v
            for c in range(C)
            for v in (train_acc[c], std_train_acc[c])
          ]
        + [avg_train_acc]          
        + [ v
            for c in range(C)
            for v in (test_acc[c], std_test_acc[c])
          ]
        + [avg_test_acc]
        + [ v
            for c in range(C)
            for v in (prec[c], std_prec[c])
          ]
        + [avg_prec]
        + [ v
            for c in range(C)
            for v in (rec[c], std_rec[c])
          ]
        + [avg_rec] 
        + [ v
            for c in range(C)
            for v in (f1[c], std_f1[c])
          ]
        + [avg_f1, mean_time.item()]
    )

    with open(corr_filename, "a", newline="") as f:
        writer = csv.writer(f)
        formatted_row = [f"{x:.6f}" if isinstance(x, (float, int)) else x for x in row]
        writer.writerow(formatted_row)
