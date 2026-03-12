import networkx as nx
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from torch_geometric.utils import from_networkx
from torch_geometric.nn import GCNConv
G = nx.Graph()
G.add_node(0, x=[0.9], y=1)
G.add_node(1, x=[0.8], y=1)
G.add_node(2, x=[0.7], y=1)
G.add_node(3, x=[0.2], y=0)
G.add_node(4, x=[0.1], y=0)
G.add_edges_from([
    (0,1), (0,2), (1,2),
    (2,3), (3,4)
])
data = from_networkx(G)
data.x = data.x.float()
data.y = data.y.long()

class CancerGNN(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = GCNConv(1, 16)
        self.conv2 = GCNConv(16, 2)

    def forward(self, data):
        x, edge_index = data.x, data.edge_index
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = self.conv2(x, edge_index)
        return F.log_softmax(x, dim=1)
model = CancerGNN()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
for epoch in range(200):
    optimizer.zero_grad()
    out = model(data)
    loss = F.nll_loss(out, data.y)
    loss.backward()
    optimizer.step()

print("Training finished")
pred = model(data).argmax(dim=1)
print("\nCell predictions:")
for i in range(len(pred)):
    print(f"Cell {i} →", "Cancer" if pred[i] == 1 else "Normal")
color_map = []
for i in pred:
    if i == 1:
        color_map.append("red")
    else:
        color_map.append("green")

plt.figure(figsize=(6,6))
pos = nx.spring_layout(G)
nx.draw(G, pos, with_labels=True, node_color=color_map, node_size=1000)
plt.title("Cancer (red) vs Normal (green) Cells")
plt.show()
