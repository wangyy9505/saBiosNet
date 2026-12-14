
import sys
import copy
import pickle

sys.path.append('..')

import torch
from torch import nn, optim
from torch.utils.data import Dataset, DataLoader
import pandas as pd

from sklearn.metrics import roc_auc_score

from model import SparseCell


class OmicsData(Dataset):

    def __init__(self, omics_data, resp):
        super(OmicsData, self).__init__()
        self.omics_data = omics_data
        self.resp = resp

    def __len__(self):
        return self.omics_data.size(0)

    def __getitem__(self, idx):
        omics_x = self.omics_data[idx, :]
        resp = self.resp[idx]
        return omics_x, resp


def pretrain():
    with open('pretrain_data.pkl', 'rb') as f:
        predata = pickle.load(f)

    data = torch.FloatTensor(predata['data'].values)
    resp = torch.LongTensor(predata['resp'])
    maps = [torch.FloatTensor(x.values) for x in predata['maps']]

    device = torch.device('cuda:1')
    batch_size = 8
    learn_rate = 0.01
    weight_decay = 1e-4
    epochs = 30

    dataloader = DataLoader(
        OmicsData(data, resp), batch_size=batch_size, shuffle=True,
        drop_last=data.size(0) % batch_size == 1
    )

    torch.manual_seed(1234)
    resp_model = SparseCell(maps=maps, drop_p=0.).to(device)

    optimizer = optim.Adam(
        resp_model.parameters(), lr=learn_rate, weight_decay=weight_decay
    )
    criterion = nn.CrossEntropyLoss()

    resp_model.train()
    best_auc = .0
    epo_loss, epo_auc = [], []
    for epo in range(epochs):
        epoch_loss = .0
        ytrue, ypred = [], []
        for x, y in dataloader:
            x, y = x.to(device), y.to(device)
            output = resp_model(x)
            loss = criterion(output, y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            ytrue.append(y)
            ypred.append(output)
        with torch.no_grad():
            ytrue = torch.cat(ytrue, dim=0).cpu().numpy()
            ypred = torch.softmax(torch.cat(ypred, dim=0), dim=1).cpu().numpy()
            auroc = roc_auc_score(ytrue, ypred[:, 1])
            epo_auc.append(auroc)

            epoch_loss /= len(ytrue)
            epo_loss.append(epoch_loss)
            print('Epoch: {}, Loss: {:.4f}, AUC: {:.4f}'.format(
                epo, epoch_loss, auroc
            ))

            if auroc > best_auc:
                best_auc = auroc
                wt = copy.deepcopy(resp_model).cpu().state_dict()

    pd.DataFrame({'Loss': epo_loss, 'auroc': epo_auc}).to_csv(
        'pretrain_metrics.csv', index=None
    )
    with open('pretrain_wt.pkl', 'wb') as f:
        pickle.dump(wt, f)


if __name__ == '__main__':
    pretrain()
