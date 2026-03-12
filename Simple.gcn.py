# simple_gcn.py

# ----------------------------
# 1️⃣ Import libraries
# ----------------------------
import torch
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv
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
# 3️⃣ Define Simple GCN
# ----------------------------
class SimpleGCN(torch.nn.Module):
    def __init__(self, in_features, hidden_features, out_features):
        super(SimpleGCN, self).__init__()
        self.gcn1 = GCNConv(in_features, hidden_features)
        self.gcn2 = GCNConv(hidden_features, out_features)

    def forward(self, data):
        x, edge_index = data.x, data.edge_index
        x = self.gcn1(x, edge_index)
        x = F.relu(x)
        x = self.gcn2(x, edge_index)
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
        if (epoch+1) % 10 == 0:
            print(f'Epoch {epoch+1}, Loss: {loss.item():.4f}')
    model.eval()
    with torch.no_grad():
        preds = model(data)
        print("Predicted probabilities:\n", preds)
        print("Predicted classes:", preds.argmax(dim=1))

# ----------------------------
# 5️⃣ Run model
# ----------------------------
print("===== Training GCN =====")
model_gcn = SimpleGCN(3, 4, 2)
train(model_gcn, data, y)
