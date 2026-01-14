
import torch

class Data(object):
    def __init__(self, x=None, edge_index=None, edge_attr=None, y=None, pos=None, **kwargs):
        self.x = x
        self.edge_index = edge_index
        self.edge_attr = edge_attr
        self.y = y
        self.pos = pos
        self.batch = None # Assigned by Batch
        
        for key, value in kwargs.items():
            setattr(self, key, value)
            
    def __repr__(self):
        return f'Data(x={self.x.shape if self.x is not None else None}, edge_index={self.edge_index.shape if self.edge_index is not None else None})'

    @property
    def num_nodes(self):
        if self.x is not None:
            return self.x.size(0)
        if self.edge_index is not None:
             return self.edge_index.max().item() + 1
        return 0

    def to(self, device):
        for key, value in self.__dict__.items():
            if isinstance(value, torch.Tensor):
                setattr(self, key, value.to(device))
        return self

class Batch(Data):
    def __init__(self, batch=None, **kwargs):
        super().__init__(**kwargs)
        self.batch = batch
        
    @staticmethod
    def from_data_list(data_list, follow_batch=None, exclude_keys=None):
        if len(data_list) == 0:
            return Batch()
            
        # Merge data
        keys = [k for k in data_list[0].__dict__.keys() if data_list[0].__dict__[k] is not None]
        
        batch_map = {}
        batch_slice = [0]
        cumsum = 0
        
        for k in keys:
            batch_map[k] = []
            
        batch_vec = []
        
        for i, data in enumerate(data_list):
            num_nodes = data.num_nodes
            batch_vec.append(torch.full((num_nodes,), i, dtype=torch.long))
            
            for k in keys:
                item = getattr(data, k)
                if k == 'edge_index':
                   # Shift indices
                   item = item + cumsum
                batch_map[k].append(item)
                
            cumsum += num_nodes
            batch_slice.append(cumsum)
            
        # Stack/Cat
        merged_kwargs = {}
        for k, v in batch_map.items():
            if k == 'edge_index':
                merged_kwargs[k] = torch.cat(v, dim=1)
            elif torch.is_tensor(v[0]):
                 # Basic concatenation for features
                 merged_kwargs[k] = torch.cat(v, dim=0)
            else:
                 merged_kwargs[k] = v # Keep as list?
                 
        batch_idx = torch.cat(batch_vec, dim=0)
        
        return Batch(batch=batch_idx, **merged_kwargs)
