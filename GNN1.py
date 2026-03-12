import torch
import networkx as nx
import numpy as np

G = nx.Graph()
G.add_nodes_from(['A', 'B', 'C', 'D'])
G.add_edges_from([('A', 'B'), ('B', 'C'), ('C', 'D'), ('D', 'A'), ('B', 'C')])

A = nx.to_numpy_array(G)
edge_index = torch.tensor(np.array(A.nonzero()), dtype=torch.long)
print ("Adjacency matrix:")
print (A)
print ("\nEdge index:")
print (edge_index)