import torch
import pickle
import numpy as np
import copy as copy
from tqdm import tqdm
from pathlib import Path
from torch.multiprocessing import Manager
from torch.utils.data import Dataset, DataLoader

from ssl_neuron.utils import subsample_graph, rotate_graph, jitter_node_pos, translate_soma_pos, get_leaf_branch_nodes, compute_node_distances, drop_random_branch, remap_neighbors, neighbors_to_adjacency_torch


class GraphDataset(Dataset):
    """ Dataset of neuronal graphs.

    Neuronal graphs are assumed to be soma-centered (i.e. soma node
    position is (0, 0, 0) and axons have been removed. Node positions
    are assumed to be in microns and y-axis is orthogonal to the pia.
    """
    def __init__(self, config, mode='train', inference=False):

        self.config = config
        self.mode = mode
        self.inference = inference
        data_path = config['data']['path']

        # which file version to read 
        self.features_file = config['data'].get('features_file', 'features.npy')
        self.neighbors_file = config['data'].get('neighbors_file', 'neighbors.pkl')

        # Center Soma to (0,0,0) in memory, the data does not change
        self.center_soma = config['data'].get('center_soma', False)

        # Augmentation parameters.
        self.jitter_var = config['data']['jitter_var']
        self.rotation_axis = config['data']['rotation_axis']
        self.n_drop_branch = config['data']['n_drop_branch']
        self.translate_var = config['data']['translate_var']
        self.n_nodes = config['data']['n_nodes']

        # Subsampling that keeps every leaf and branching point (only nodes with 2 neighbors are removed).
        self.keep_topology = config['data'].get('keep_topology', False)

        # iBOT masks, made only when the model has an iBOT loss. Per view, with probability ibot_mask_prob, a fraction
        # of the nodes drawn uniformly from ibot_mask_ratio is hidden from the student:
        #   'neighbourhood' (default) = pieces of dendrite around random centres: every node within a radius drawn from
        #                   ibot_mask_radius (um, measured along the tree), anywhere in the tree;
        #   'terminal'    = the ends of terminal branches;
        #   'stem'        = one whole soma stem whose size is within ibot_mask_ratio.
        self.ibot = config['model'].get('ibot_weight', 0.) > 0
        self.ibot_mask = config['data'].get('ibot_mask', 'neighbourhood')
        self.ibot_mask_prob = config['data'].get('ibot_mask_prob', 0.5)
        self.ibot_mask_ratio = config['data'].get('ibot_mask_ratio', [0.1, 0.4])
        self.ibot_mask_radius = config['data'].get('ibot_mask_radius', [20., 60.])
        assert self.ibot_mask in ('neighbourhood', 'terminal', 'stem'), self.ibot_mask

        # Load cell ids.
        cell_ids = list(np.load(Path(data_path, f'{mode}_ids.npy')))

        # Load graphs.
        self.manager = Manager()
        self.cells = self.manager.dict()
        count = 0
        for cell_id in tqdm(cell_ids):
            # Adapt for datasets where this is not true.
            soma_id = 0

            features = np.load(Path(data_path, 'skeletons', str(cell_id), self.features_file))
            with open(Path(data_path, 'skeletons', str(cell_id), self.neighbors_file), 'rb') as f:
                neighbors = pickle.load(f)

            assert len(features) == len(neighbors)

            # Centering
            if self.center_soma:
                features[:, :3] = (features[:, :3] - features[soma_id, :3]).copy()

            if len(features) >= self.n_nodes or self.inference:
                
                # Subsample graphs for faster processing during training.
                neighbors, not_deleted = subsample_graph(neighbors=neighbors, 
                                                         not_deleted=set(range(len(neighbors))), 
                                                         keep_nodes=1000, 
                                                         protected=[soma_id],
                                                         keep_topology=self.keep_topology)
                # Remap neighbor indices to 0..999.
                neighbors, subsampled2new = remap_neighbors(neighbors)
                soma_id = subsampled2new[soma_id]

                # Accumulate features of subsampled nodes.
                features = features[list(subsampled2new.keys()), :3]

                leaf_branch_nodes = get_leaf_branch_nodes(neighbors)
                # Using the distances we can infer the direction of an edge.
                distances = compute_node_distances(soma_id, neighbors)

                item = {
                    'cell_id': cell_id,
                    'features': features, 
                    'neighbors': neighbors,
                    'distances': distances,
                    'soma_id': soma_id,
                    'leaf_branch_nodes': leaf_branch_nodes,
                }

                self.cells[count] = item
                count += 1

        self.num_samples = len(self.cells)

    def __len__(self):
        return self.num_samples

    def _delete_subbranch(self, neighbors, soma_id, distances, leaf_branch_nodes):

        leaf_branch_nodes = set(leaf_branch_nodes)
        not_deleted = set(range(len(neighbors))) 
        for i in range(self.n_drop_branch):
            neighbors, drop_nodes = drop_random_branch(leaf_branch_nodes, neighbors, distances, keep_nodes=self.n_nodes)
            not_deleted -= drop_nodes
            leaf_branch_nodes -= drop_nodes
            
            if len(leaf_branch_nodes) == 0:
                break

        return not_deleted

    def _reduce_nodes(self, neighbors, soma_id, distances, leaf_branch_nodes):
        neighbors2 = {k: set(v) for k, v in neighbors.items()}

        # Delete random branches.
        not_deleted = self._delete_subbranch(neighbors2, soma_id, distances, leaf_branch_nodes)

        # Subsample graphs to fixed number of nodes.
        neighbors2, not_deleted = subsample_graph(neighbors=neighbors2, not_deleted=not_deleted, keep_nodes=self.n_nodes, protected=soma_id,
                                                  keep_topology=self.keep_topology)

        # Compute new adjacency matrix.
        adj_matrix = neighbors_to_adjacency_torch(neighbors2, not_deleted)
        
        assert adj_matrix.shape == (self.n_nodes, self.n_nodes), '{} {}'.format(adj_matrix.shape)
        
        return neighbors2, adj_matrix, not_deleted
    
    
    def _ibot_mask(self, neighbors, nodes, soma_id, pos):
        """ iBOT mask of one view: True = the student sees the mask token instead of this node's position.

        Holes are whole pieces of the tree, never single nodes: a single hidden node is about the average of its two
        neighbours, a hidden piece of dendrite is not. The soma is never masked.

        Args:
            neighbors: dict of neighbors per node of the view
            nodes: node ids of the view in row order
            soma_id: node id of the soma
            pos: xyz of the view's nodes in row order (before rotation and jitter), for distances along the tree
        """
        n = len(nodes)
        mask = torch.zeros(n, dtype=torch.bool)
        if torch.rand(1).item() >= self.ibot_mask_prob:
            return mask
        row = {v: i for i, v in enumerate(nodes)}
        low, high = self.ibot_mask_ratio
        budget = (low + (high - low) * torch.rand(1).item()) * n

        if self.ibot_mask == 'neighbourhood':
            # Balls along the tree: all nodes within a geodesic radius of a random centre, until the budget is hidden.
            # Holes can be anywhere (interior, branch points, ends); they don't extend through the soma.
            r_low, r_high = self.ibot_mask_radius
            centres = [v for v in nodes if v != soma_id]
            masked = set()
            for _ in range(100):
                if len(masked) >= budget:
                    break
                centre = centres[torch.randint(len(centres), (1,)).item()]
                radius = r_low + (r_high - r_low) * torch.rand(1).item()
                dist, queue = {centre: 0.}, [centre]
                for v in queue:                              # a tree has one path per pair: BFS gives the distances
                    for u in neighbors[v]:
                        if u not in dist and u != soma_id:
                            d = dist[v] + float(np.linalg.norm(pos[row[u]] - pos[row[v]]))
                            if d <= radius:
                                dist[u] = d
                                queue.append(u)
                if len(masked | dist.keys()) <= high * n:
                    masked.update(dist)
            mask[[row[v] for v in masked]] = True
            return mask

        # 'terminal' and 'stem': closed downstream, i.e. when a node is masked, everything beyond it (away from the
        # soma) is masked too.

        # Tree directions: parent and children of every node, from a breadth-first walk out of the soma.
        parent, order = {soma_id: None}, [soma_id]
        for v in order:
            for u in neighbors[v]:
                if u not in parent:
                    parent[u] = v
                    order.append(u)
        children = {v: [] for v in order}
        for v in order[1:]:
            children[parent[v]].append(v)

        def downstream(v):
            out, stack = [], [v]
            while stack:
                u = stack.pop()
                out.append(u)
                stack.extend(children[u])
            return out

        masked = set()
        if self.ibot_mask == 'stem':
            # One soma stem, picked through a random node (big stems more often), among stems of low * n to high * n.
            stems = [downstream(c) for c in children[soma_id]]
            stems = [stem for stem in stems if low * n <= len(stem) <= high * n]
            if stems:
                sizes = torch.tensor([len(stem) for stem in stems], dtype=torch.float)
                masked.update(stems[torch.multinomial(sizes, 1).item()])
        if not masked:
            # 'terminal' (or no stem of a fitting size): the ends of terminal branches, cut at random nodes, until the
            # drawn fraction is hidden. Candidates = nodes whose downstream part does not branch.
            unbranched = {}
            for v in reversed(order):
                unbranched[v] = len(children[v]) == 0 or (len(children[v]) == 1 and unbranched[children[v][0]])
            candidates = [v for v in order[1:] if unbranched[v]]
            while len(masked) < budget and candidates:
                v = candidates[torch.randint(len(candidates), (1,)).item()]
                piece = downstream(v)
                if len(masked) + len(piece) <= high * n:
                    masked.update(piece)
                candidates = [u for u in candidates if u not in masked and u != v]

        mask[[row[v] for v in masked]] = True
        return mask

    def _augment_node_position(self, features):
        # Extract positional features (xyz-position).
        pos = features[:, :3]

        # Rotate (random 3D rotation or rotation around specific axis).
        rot_pos = rotate_graph(pos, axis=self.rotation_axis)

        # Randomly jitter node position.
        jittered_pos = jitter_node_pos(rot_pos, scale=self.jitter_var)
        
        # Translate neuron position as a whole.
        jittered_pos = translate_soma_pos(jittered_pos, scale=self.translate_var)
        
        features[:, :3] = jittered_pos

        return features
    

    def _augment(self, cell):

        features = cell['features']
        neighbors = cell['neighbors']
        distances = cell['distances']

        # Reduce nodes to N == n_nodes via subgraph deletion and subsampling.
        neighbors2, adj_matrix, not_deleted = self._reduce_nodes(neighbors, [int(cell['soma_id'])], distances, cell['leaf_branch_nodes'])

        # Extract features of remaining nodes.
        new_features = features[not_deleted].copy()
       
        # Augment node position via rotation and jittering.
        new_features = self._augment_node_position(new_features)

        if self.ibot:
            return new_features, adj_matrix, self._ibot_mask(neighbors2, not_deleted, int(cell['soma_id']),
                                                             features[not_deleted])
        return new_features, adj_matrix
    
    def __getsingleitem__(self, index): 
        cell = self.cells[index]
        return cell['features'], cell['neighbors']
    
    
    def __getitem__(self, index): 
        cell = self.cells[index]

        # iBOT: each view also gets its mask.
        if self.ibot:
            features1, adj_matrix1, mask1 = self._augment(cell)
            features2, adj_matrix2, mask2 = self._augment(cell)
            return features1, features2, adj_matrix1, adj_matrix2, mask1, mask2

        # Compute two different views through augmentations.
        features1, adj_matrix1 = self._augment(cell)
        features2, adj_matrix2 = self._augment(cell)

        return features1, features2, adj_matrix1, adj_matrix2
    

def build_dataloader(config, use_cuda=torch.cuda.is_available()):

    kwargs = {'num_workers':config['data']['num_workers'], 'pin_memory':True, 'persistent_workers': True} if use_cuda else {}

    train_loader = DataLoader(
            GraphDataset(config, mode='train'),
            batch_size=config['data']['batch_size'], 
            shuffle=True, 
            drop_last=True,
            **kwargs)

    val_dataset = GraphDataset(config, mode='val')
    batch_size = val_dataset.num_samples if val_dataset.__len__() < config['data']['batch_size'] else config['data']['batch_size']
    val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            drop_last=True,
            **kwargs)

    return train_loader, val_loader