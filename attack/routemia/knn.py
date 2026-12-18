import torch
from torch.utils.data import Dataset

class ModelNotFit(Exception):
    pass

class NotAvailableFeature(Exception):
    pass

class PyNN():
    def __init__(self, distance:str = 'euc') -> None:
        '''
        Distances can be:
            - euc: Euclidean distance
            - sqd: Squared euclidean distance
            - max: Tchebychev distance (maximum metric)
            - cab: Taxicab distance or Manhattan distance
        '''
        self.constellation = None
        self.dim = None
        self.available_dist = ['euc', 'sqd', 'max', 'cab']
        self.ensure_distance(distance)
        self.distance = distance

    def fit(self, constellation:torch.Tensor)-> None:
        self.constellation = torch.as_tensor(constellation, dtype=torch.float32)
        self.dim = len(self.constellation.shape)-1

    def set_distance(self, distance: str)-> None:
        self.ensure_distance(distance)
        self.distance = distance

    def ensure_distance(self, distance):
        if distance not in self.available_dist:
            raise NotAvailableFeature(f'Feature not available {distance}, currently only available distances: {self.available_dist}')

    def _pairwise_distances(self, X:torch.Tensor)-> torch.Tensor:
        '''
        Distances between every row of X (M, D) and every row of the
        constellation (N, D) in one shot, giving an (M, N) matrix.

        euc / cab / max map onto torch.cdist with p = 2 / 1 / inf; sqd is
        the squared euclidean distance. This replaces the per-sample Python
        loop, which was the runtime bottleneck (M x N x D work executed one
        test sample at a time).
        '''
        if self.distance == 'euc':
            return torch.cdist(X, self.constellation, p=2)
        elif self.distance == 'sqd':
            return torch.cdist(X, self.constellation, p=2).pow(2)
        elif self.distance == 'cab':
            return torch.cdist(X, self.constellation, p=1)
        elif self.distance == 'max':
            return torch.cdist(X, self.constellation, p=float('inf'))

    def compute_distance(self, X:torch.Tensor)-> torch.Tensor:
        '''
        Distances from ONE trajectory X (D,) to each point in the
        constellation (kept for backward compatibility; predict() no longer
        goes through here).
        '''
        return self._pairwise_distances(
            torch.as_tensor(X, dtype=torch.float32).reshape(1, -1)).squeeze(0)

    def kneighbours(self, X:torch.Tensor, k:int=4)-> tuple:
        '''
        ## Inputs:
        - X: A single trajectory that we want to check if it is similar to the original data.
        - k: the number of k nearest neighbours we want to see in the output
        ## Outputs:
        - dist: Distances to the first k-nearest neighbours
        - knn_indices: Indexes of the k-nearest neighbours
        '''
        if self.dim != None and self.dim>0:
            dist = self.compute_distance(X)
            knn_dist, knn_indices = dist.topk(k, largest=False, sorted=True)
            return knn_dist, knn_indices
        else:
            raise ModelNotFit('The model has not been fit with the constellation or the constellation is empty. Before using model.kneighbours use model.fit with a propper constellation')

    def predict(self, test:Dataset, k:int = 2, chunk_size:int = 2048):
        '''
        k-nearest-neighbour distances for every sample in `test`, fully
        vectorized.
        '''
        if self.dim is None or self.dim <= 0:
            raise ModelNotFit('The model has not been fit with the constellation or the constellation is empty. Before using model.predict use model.fit with a propper constellation')

        if hasattr(test, 'data') and hasattr(test, 'labels'):
            X = torch.as_tensor(test.data, dtype=torch.float32)
            labels = torch.as_tensor(test.labels, dtype=torch.float32).reshape(-1)
        else:
            rows, labs = [], []
            for item in test:
                if isinstance(item, (tuple, list)):
                    rows.append(torch.as_tensor(item[0], dtype=torch.float32))
                    labs.append(float(item[1]))
                else:
                    rows.append(torch.as_tensor(item, dtype=torch.float32))
                    labs.append(0.0)
            X = torch.stack(rows)
            labels = torch.tensor(labs, dtype=torch.float32)

        k = min(k, self.constellation.shape[0])
        dist_chunks, idx_chunks = [], []
        for start in range(0, X.shape[0], chunk_size):
            chunk = X[start:start + chunk_size]
            d = self._pairwise_distances(chunk)            # (chunk, N)
            kd, ki = d.topk(k, dim=1, largest=False, sorted=True)
            dist_chunks.append(kd)
            idx_chunks.append(ki)

        distances = torch.cat(dist_chunks, dim=0)
        idx = torch.cat(idx_chunks, dim=0).long()
        return distances, idx, labels
