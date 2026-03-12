# simple_gnn_graph.py

# ----------------------------
# 1️⃣ Import libraries
# ----------------------------
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data
import networkx as nx
import matplotlib.pyplot as plt

# ----------------------------
# 2️⃣ Create a simple graph
# ----------------------------
x = torch.tensor([[1,2,3],
                  [2,3,1],
                  [3,1,2],
                  [1,0,1]], dtype=torch.float)

edge_index = torch.tensor([[0,1,1,2,2,3],
                           [1,0,2,1,3,2]], dtype=torch.long)

data = Data(x=x, edge_index=edge_index)
y = torch.tensor([0,1,0,1], dtype=torch.long)

# ----------------------------
# 3️⃣ Define Simple GNN
# ----------------------------
class SimpleGNN(torch.nn.Module):
    def __init__(self, in_features, hidden_features, out_features):
        super(SimpleGNN, self).__init__()
        self.lin1 = nn.Linear(in_features, hidden_features)
        self.lin2 = nn.Linear(hidden_features, out_features)

    def forward(self, data):
        x = data.x
        row, col = data.edge_index
        agg = torch.zeros_like(x)
        for i in range(x.size(0)):
            agg[i] = x[i] + x[col[row==i]].sum(dim=0)
        x = self.lin1(agg)
        x = F.relu(x)
        x = self.lin2(x)
        return F.log_softmax(x, dim=1)

# ----------------------------
# 4️⃣ Training function
# ----------------------------
def train(model, data, y, epochs=50):
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        out = model(data)
        loss = F.nll_loss(out, y)
        loss.backward()
        optimizer.step()
    model.eval()
    with torch.no_grad():
        preds = model(data)
    return preds

# ----------------------------
# 5️⃣ Run model
# ----------------------------
model_gnn = SimpleGNN(3, 4, 2)
preds = train(model_gnn, data, y)

# ----------------------------
# 6️⃣ Visualize graph
# ----------------------------
G = nx.Graph()
edges = edge_index.t().tolist()
G.add_edges_from(edges)

# Node colors based on predicted class
node_colors = preds.argmax(dim=1).numpy()

nx.draw(G, with_labels=True, node_color=node_colors, cmap=plt.cm.Set1, node_size=800)
plt.title("Simple GNN Predictions")
plt.show()
     

