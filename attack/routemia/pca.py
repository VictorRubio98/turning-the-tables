import torch

class ModelNotFit(Exception):
    pass

class PCA():

    def __init__(self) -> None:
        '''
        Initializer of the PCA class.
        '''
        self.U = None
        self.S = None
        self.Vh = None
        self.mean = None

    def get_vectors(self)-> torch.Tensor:
        self._check_fit()
        # principal directions as columns (D, D), i.e. the classical V
        return self.Vh.T

    def get_n_components(self, desired_variance:float=0.90)->int:
        '''
        Return the number of components needed to get a specific cumulative variance.
        '''
        cum_var = self.calculate_cumulative_variance()
        n_components = (torch.sum( cum_var < desired_variance) + 1).item()
        return n_components

    def perform_svd(self, dataset:torch.Tensor)->None:
        '''
        Fit the PCA on `dataset` (N, D).
        '''
        self.mean = dataset.mean(dim=0, keepdim=True)
        self.U, self.S, self.Vh = torch.linalg.svd(dataset - self.mean, full_matrices=False)

    def _check_fit(self)->None:
        if self.Vh is None or self.S is None:
            raise ModelNotFit('The PCA class is empty. Please perform the singular value decomposition first using perform_svd()')

    def calculate_cumulative_variance(self):
        '''
        Calculate the cumulative variance explained by the principal components.
        '''
        self._check_fit()
        # Calculate the variance explained by each principal component
        var = (self.S ** 2) / torch.sum(self.S ** 2)

        # Calculate the cumulative variance explained
        cum_var = torch.cumsum(var, dim=0)

        return cum_var

    def apply(self, data:torch.Tensor, n_components:int)->torch.Tensor:
        '''
        Project `data` (M, D) onto the first n_components principal
        directions, using the training mean for centering.
        '''
        self._check_fit()
        return torch.matmul(data - self.mean, self.Vh[:n_components, :].T)
