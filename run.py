import os
from scipy.io import loadmat, savemat
from sklearn.preprocessing import StandardScaler
import sys
import numpy as np
import torch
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
from scipy.stats import pearsonr


SEED = 135
np.random.seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.set_default_device(device)
torch.cuda.empty_cache()
gc.collect()


# ---------------
# load the data:
# ---------------
# define paths
data_folder = "../data"
params_folder = "./params"
result_folder = "./results"
plots_folder = "./plots"
#kfold_filename = "kfold_file200.mat"#
#"sankar_da_kfold.mat" #"kfold_file150.mat" 0# "kfold_file200.mat"#

# dataset
dataset = sys.argv[11]
model_name = sys.argv[12]
if model_name == 'model5':
    from model5 import myModel
elif model_name in ['model4', 'model4_no_SGN']:
    from model4 import myModel
elif model_name in ['model6']:
    from model6 import myModel
elif model_name == 'model2_new':
    from model4a import myModel
elif model_name == 'model4a':
    from model2 import myModel
elif model_name == 'model3':
    from model3 import myModel
elif model_name == 'pca_based':
    from pca_based import myModel
     
num_folds = 5
data = loadmat(f"{data_folder}/{dataset}.mat")

X = data["snp"]
Y = data["fmri"]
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

# normalize the data
X_mean = np.mean(X, axis=0)
Y_mean = np.mean(Y, axis=0)
X_std = np.std(X, axis=0)
Y_std = np.std(Y, axis=0)
x_idx = np.where(X_std == 0)[0]
X_std[x_idx] += 1e-6
y_idx = np.where(Y_std == 0)[0]
Y_std[y_idx] += 1e-6

scaler = StandardScaler()
X = scaler.fit_transform(X)

scaler = StandardScaler()
X = scaler.fit_transform(X)

#X = (X - X_mean) / X_std
#Y = #(Y - Y_mean) / Y_std
label = torch.tensor(label)

X = torch.tensor(X, dtype=torch.float32)
Y = torch.tensor(Y, dtype=torch.float32)

# get prepared group info
groupX, groupY, groupX_indices, groupY_indices = prepare_group_info(dataset) # input the dataset_name
group_info = [groupX, groupY, groupX_indices, groupY_indices]

K = len(groupX)
L = len(groupY)
print(f"K={K}, L={L}", file=sys.stderr, flush=True)

# optimized hyperparameters:
# between-class scatter
lambda1 = float(sys.argv[1])
lambda2 = float(sys.argv[2])
# l2-norm
alpha1 = float(sys.argv[3])
alpha2 = float(sys.argv[4])
# l1-norm
beta1 = float(sys.argv[5])
beta2 = float(sys.argv[6])
# graphnet
gamma1 = float(sys.argv[7])
gamma2 = float(sys.argv[8])
# laplacian difference
eta1 = float(sys.argv[9])
eta2 = float(sys.argv[10])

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

os.makedirs(f"./plots/{model_name}/diff_U_curve/{dataset}/{params}", exist_ok=True)
os.makedirs(f"./plots/{model_name}/diff_V_curve/{dataset}/{params}", exist_ok=True)
os.makedirs(f"./plots/{model_name}/loss_curve/{dataset}/{params}", exist_ok=True)

#'''
# initialize trainable parameters:
Bx_init = torch.zeros(p, K, C, dtype=torch.float32)
By_init = torch.zeros(q, L, C, dtype=torch.float32)
Wx_init = torch.ones(K, C, dtype=torch.float32) / np.sqrt(K)
Wy_init = torch.ones(L, C, dtype=torch.float32) / np.sqrt(L)

# filling the diagonal blocks of Bx and By with 1's
for i in range(K):
    # elem_i = 1 / groupX[i]
    Bx_init[groupX_indices[i] : groupX_indices[i] + groupX[i], i, :] = 1
    # print(f"Bx_init={Bx_init[groupX_indices[i] : groupX_indices[i] + groupX[i], i, :]}")

for j in range(L):
    # elem_j = 1 / groupY[j]
    By_init[groupY_indices[j] : groupY_indices[j] + groupY[j], j, :] = 1
    # print(f"By_init={By_init[groupY_indices[j] : groupY_indices[j] + groupY[j], j, :]}")


all_Ux = torch.zeros((p, C, num_folds), dtype=torch.float32)
all_Uy = torch.zeros((q, C, num_folds), dtype=torch.float32)
all_Bx = torch.zeros((p, K, C, num_folds), dtype=torch.float32)
all_By = torch.zeros((q, L, C, num_folds), dtype=torch.float32)
all_Wx = torch.zeros((K, C, num_folds), dtype=torch.float32)
all_Wy = torch.zeros((L, C, num_folds), dtype=torch.float32)

all_corr = torch.zeros(
    (C, num_folds), dtype=torch.float32
)  # (num_folds, C) [stored in cpu]
avg_Ux = torch.zeros(p, C, dtype=torch.float32)
avg_Uy = torch.zeros(q, C, dtype=torch.float32)
avg_Bx = torch.zeros((p, K, C), dtype=torch.float32)
avg_By = torch.zeros((q, L, C), dtype=torch.float32)
avg_Wx = torch.zeros((K, C), dtype=torch.float32)
avg_Wy = torch.zeros((L, C), dtype=torch.float32)

train_corr = torch.zeros(C, num_folds, dtype=torch.float32)  # (C, num_folds)
test_corr = torch.zeros(C, num_folds, dtype=torch.float32)  # (C, num_folds)
avg_train_corr = torch.zeros(C, dtype=torch.float32)  # C
std_train_corr = torch.zeros(C, dtype=torch.float32)  # C
avg_test_corr = torch.zeros(C, dtype=torch.float32)  # C
std_test_corr = torch.zeros(C, dtype=torch.float32)  # C

num_elems = torch.zeros(C, dtype=torch.float32)

# -------------------
# find CCC for kfold:
# -------------------
print("\nkfold CCC report:\n-------------------")
for fold in range(num_folds):
    print(f"\nfold_{fold}:")
    print("--------------")
    kfold_info = kfold_file[f"fold-{fold}"].item()
    train_idx = kfold_info[0][0]
    test_idx = kfold_info[1][0]
    # print(label.shape)

    X_train = X[train_idx]
    Y_train = Y[train_idx]
    label_train = label[train_idx]

    X_test = X[test_idx]
    Y_test = Y[test_idx]
    label_test = label[test_idx]
    
    # calculate number of elements from each class
    for c in range(C):
        idx = (label_train == c)
        num_elems[c] = idx.sum()
    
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
    U_new, V_new, Bx_new, By_new, Wx_new, Wy_new, losses, diff_U_list, diff_V_list = myModel(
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
    print(f"time={time_taken} sec")

    # plot the losses:
    plot(
        losses[1:],
        f"./plots/{model_name}/loss_curve/{dataset}/{params}/loss_curve_fold-{fold}_{params}",
        f"loss_per_iter_fold-{fold}",
    )

    for c in range(C):
        # plot diff_U and diff_V curves for each c:
        plot(
            diff_U_list[c][1:],
            f"./plots/{model_name}/diff_U_curve/{dataset}/{params}/diff_U{c}_fold-{fold}_{params}",
            f"{dataset}_diff_U{c}_fold-{fold}",
        )
        plot(
            diff_V_list[c][1:],
            f"./plots/{model_name}/diff_V_curve/{dataset}/{params}/diff_V{c}_fold-{fold}_{params}",
            f"{dataset}_diff_U{c}_fold-{fold}",
        )

        all_Ux[:, c, fold] = U_new[:, c]
        all_Uy[:, c, fold] = V_new[:, c]
        all_Bx[:, :, c, fold] = Bx_new[:, :, c]
        all_By[:, :, c, fold] = By_new[:, :, c]
        all_Wx[:, c, fold] = Wx_new[:, c]
        all_Wy[:, c, fold] = Wy_new[:, c]
        X_proj_train = X_train @ U_new[:, c]
        Y_proj_train = Y_train @ V_new[:, c]
        X_proj_test = X_test @ U_new[:, c]
        Y_proj_test = Y_test @ V_new[:, c]        
        corr_train, _ = pearsonr(X_proj_train.cpu().numpy(), Y_proj_train.cpu().numpy())
        corr_test, _ = pearsonr(X_proj_test.cpu().numpy(), Y_proj_test.cpu().numpy())

        train_corr[c, fold] = abs(torch.tensor(corr_train))#abs(torch.corrcoef(torch.vstack([X_proj_train, Y_proj_train])))[0, 1].item() # abs(torch.tensor(corr_train, dtype=torch.float32).item()) #
        test_corr[c, fold] = abs(torch.tensor(corr_test))#abs(torch.corrcoef(torch.vstack([X_proj_test, Y_proj_test])))[0, 1].item() #abs(torch.tensor(corr_test, dtype=torch.float32).item())  # 
    print(f"train_corr={train_corr[:,fold].T}\ntest_corr={test_corr[:,fold].T}")

for c in range(C):
    # calculate the avg and std across all folds:
    avg_Ux[:, c] = torch.mean(abs(all_Ux[:, c, :]), dim=-1)
    avg_Uy[:, c] = torch.mean(abs(all_Uy[:, c, :]), dim=-1)
    avg_Bx[:, :, c] = torch.mean(abs(all_Bx[:, :, c, :]), dim=-1)
    avg_By[:, :, c] = torch.mean(abs(all_By[:, :, c, :]), dim=-1)
    avg_Wx[:, c] = torch.mean(abs(all_Wx[:, c, :]), dim=-1)
    avg_Wy[:, c] = torch.mean(abs(all_Wy[:, c, :]), dim=-1)

    # calculate the avg corr across all folds:
    avg_train_corr[c] = torch.mean(abs(train_corr[c, :]))
    std_train_corr[c] = torch.std(abs(train_corr[c, :]))
    avg_test_corr[c] = torch.mean(abs(test_corr[c, :]))
    std_test_corr[c] = torch.std(abs(test_corr[c, :]))

# create dictionary structure for matfile:
matfile = {
    "avg_Ux": avg_Ux.cpu().numpy(),
    "avg_Uy": avg_Uy.cpu().numpy(),
    "avg_Bx": avg_Bx.cpu().numpy(),
    "avg_By": avg_By.cpu().numpy(),
    "avg_Wx": avg_Wx.cpu().numpy(),
    "avg_Wy": avg_Wy.cpu().numpy(),
    "params": params,
}

# store U, V in a matfile:
os.makedirs(f"{params_folder}/{model_name}/{dataset}/{params}", exist_ok=True)
os.makedirs(f"{result_folder}/{model_name}/{dataset}/{params}", exist_ok=True)
#'''
avg_params_filename = (
    f"{params_folder}/{model_name}/{dataset}/{params}/avg_params_{model_name}_{dataset}_{params}.mat"
)
#'''
savemat(avg_params_filename, matfile)

# store results in a file:
corr_filename = f"{result_folder}/{model_name}/{dataset}/{params}/avg_CCC_{model_name}_{dataset}_{params}.txt"

train_CCC_str = ",".join(
    [f"{avg_train_corr[c]:.4f}±{std_train_corr[c]:.4f}" for c in range(C)]
)
test_CCC_str = ",".join(
    [f"{avg_test_corr[c]:.4f}±{std_test_corr[c]:.4f}" for c in range(C)]
)

print(f"test_corr={test_CCC_str}")
print(f"avg_test_corr={torch.mean(avg_test_corr)}")

with open(corr_filename, "w") as f:
    f.write(f"params: {params}\n")
    f.write("\navg_train_CCC:\n------------------\n")
    f.write(train_CCC_str)
    f.write("\n\navg_test_CCC:\n------------------\n")
    f.write(test_CCC_str)
    f.write(f"\n\ntime taken: {time_taken:.4f}s")
#'''
matfile = loadmat(avg_params_filename)
avg_Ux = torch.tensor(matfile['avg_Ux'], dtype=torch.float32)
avg_Uy = torch.tensor(matfile['avg_Uy'], dtype=torch.float32)
avg_Bx = torch.tensor(matfile['avg_Bx'], dtype=torch.float32)
avg_By = torch.tensor(matfile['avg_By'], dtype=torch.float32)
avg_Wx = torch.tensor(matfile['avg_Wx'], dtype=torch.float32)
avg_Wy = torch.tensor(matfile['avg_Wy'], dtype=torch.float32)

# ------------------------------
# find classification for kfold:
# ------------------------------
# define all classification metrics:
all_train_acc = np.zeros((C, num_folds))
all_acc = np.zeros((C, num_folds))
all_prec = np.zeros((C, num_folds))
all_rec = np.zeros((C, num_folds))
all_f1 = np.zeros((C, num_folds))
topk = 10

# initialize all average classification metrics
avg_train_accuracy = torch.zeros(C)
std_train_accuracy = torch.zeros(C)
avg_test_accuracy = torch.zeros(C)
std_test_accuracy = torch.zeros(C)
avg_precision = torch.zeros(C)
std_precision = torch.zeros(C)
avg_recall = torch.zeros(C)
std_recall = torch.zeros(C)
avg_f1_score = torch.zeros(C)
std_f1_score = torch.zeros(C)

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
        all_acc[c, fold] = accuracy_score(label_test_bin, label_pred)
        all_prec[c, fold] = precision_score(label_test_bin, label_pred, zero_division=0)
        all_rec[c, fold] = recall_score(label_test_bin, label_pred, zero_division=0)
        all_f1[c, fold] = f1_score(label_test_bin, label_pred, zero_division=0)

        print(f"\nfor class: {c}")
        for metric in ["acc", "prec", "rec", "f1"]:
            print(f"all_{metric} = {locals()[f'all_{metric}'][c, fold]}")

clf_filename = (
    f"{result_folder}/{model_name}/{dataset}/{params}/avg_classification_report_{model_name}_{dataset}.txt"
)
os.makedirs(f"{result_folder}/{model_name}/{dataset}/{params}", exist_ok=True)
# calculate all average and std metrics:
avg_train_accuracy = np.mean(all_train_acc, axis=1)
std_train_accuracy = np.std(all_train_acc, axis=1)
avg_test_accuracy = np.mean(all_acc, axis=1)
std_test_accuracy = np.std(all_acc, axis=1)
avg_precision = np.mean(all_prec, axis=1)
std_precision = np.std(all_prec, axis=1)
avg_recall = np.mean(all_rec, axis=1)
std_recall = np.std(all_rec, axis=1)
avg_f1_score = np.mean(all_f1, axis=1)
std_f1_score = np.std(all_f1, axis=1)


# convert all metrics into string
train_acc_str = ",".join(
    [f"{avg_train_accuracy[c]:.4f}±{std_train_accuracy[c]:.4f}" for c in range(C)]
)
test_acc_str = ",".join(
    [f"{avg_test_accuracy[c]:.4f}±{std_test_accuracy[c]:.4f}" for c in range(C)]
)
test_prec_str = ",".join(
    [f"{avg_precision[c]:.4f}±{std_precision[c]:.4f}" for c in range(C)]
)
test_rec_str = ",".join([f"{avg_recall[c]:.4f}±{std_recall[c]:.4f}" for c in range(C)])
test_f1_str = ",".join(
    [f"{avg_f1_score[c]:.4f}±{std_f1_score[c]:.4f}" for c in range(C)]
)

with open(clf_filename, "w") as f:
    f.write(f"params: {params}\n")
    f.write("\ntrain_accuracy:\n------------------\n")
    f.write(train_acc_str)
    f.write("\n\ntest_accuracy:\n------------------\n")
    f.write(test_acc_str)
    f.write(f"\nmean_test_acc: {np.mean(avg_test_accuracy)}\n")
    f.write("\n\nother_test_results:\n------------------\n")
    f.write(f"precision: {test_prec_str}")
    f.write(f"\nmean_precision: {np.mean(avg_precision)}\n")
    f.write(f"\nrecall: {test_rec_str}")
    f.write(f"\nmean_recall: {np.mean(avg_recall)}\n")
    f.write(f"\nf1_score: {test_f1_str}")
    f.write(f"\nmean_f1_score: {np.mean(avg_f1_score)}\n")

print(f"\navg_accuracy={test_acc_str}\navg_prec={test_prec_str}\navg_recall={test_rec_str}\navg_f1_score={test_f1_str}\n")

print(f"avg reports across all classes:\nacc={avg_test_accuracy.mean():.4f}\nprec={avg_precision.mean():.4f}\nrec={avg_recall.mean():.4f}\nf1_score={avg_f1_score.mean():.4f}")
# -------------------------
# plot heatmaps for synData
# -------------------------
# store plots in a file:
avg_Ux = avg_Ux.cpu().numpy() # (p, C)
avg_Uy = avg_Uy.cpu().numpy() # (q, C)

dataset_orig_mat = loadmat(f"../data/{dataset}")
os.makedirs(f"{plots_folder}/{model_name}/heatmaps/{dataset}/{params}", exist_ok=True)

# plot biomarkers selected by the given model:
vectors_U = avg_Ux.T # (C, p)
title_U = f"avg_U_{model_name}_{dataset}"
output_filename_U = f"avg_U_{model_name}_{dataset}_heatmap_{params}"

plot_all_weights(
        C,
        vectors_U,
        title_U,
        output_filename_U,
        dataset,
        model_name,
        params,
    )
 
vectors_V = avg_Uy.T # (C, q)
title_V = f"avg_V_{model_name}_{dataset}"
output_filename_V = f"avg_V_{model_name}_{dataset}_heatmap_{params}"
plot_all_weights(
        C,
        vectors_V,
        title_V,
        output_filename_V,
        dataset,
        model_name,
        params
    )

# if the dataset is synthetic, plot both ground truth and the biomarkers selected by the method
if dataset[:7] == "synData":
    # plot original weights of the biomarkers:
    vectors_U_orig = dataset_orig_mat["Ux"]
    title_U_orig = f"orig_U_{dataset}"
    output_filename_U_orig = f"orig_U_{dataset}_heatmap"
    plot_all_weights(
        C,
        vectors_U_orig,
        title_U_orig,
        output_filename_U_orig,
        dataset,
        model_name,
        params,
    )
    merge_pngs("U", model_name, dataset, params)

    vectors_V_orig = dataset_orig_mat["Uy"]
    title_V_orig = f"orig_V_{dataset}"
    output_filename_V_orig = f"orig_V_{dataset}_heatmap"
    plot_all_weights(
        C,
        vectors_V_orig,
        title_V_orig,
        output_filename_V_orig,
        dataset,
        model_name,
        params,
    )
    merge_pngs("V", model_name, dataset, params)

# for real dataset, plot the biomarkers selected only by the method
else:
    pass

