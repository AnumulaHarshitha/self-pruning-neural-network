import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt

# -------------------------------
# PRUNABLE LINEAR LAYER
# -------------------------------
class PrunableLinear(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(out_features, in_features) * 0.01)
        self.bias = nn.Parameter(torch.zeros(out_features))
        self.gate_scores = nn.Parameter(torch.randn(out_features, in_features))

    def forward(self, x):
        gates = torch.sigmoid(self.gate_scores)
        pruned_weights = self.weight * gates
        return torch.matmul(x, pruned_weights.t()) + self.bias


# -------------------------------
# MODEL
# -------------------------------
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = PrunableLinear(3072, 256)
        self.fc2 = PrunableLinear(256, 128)
        self.fc3 = PrunableLinear(128, 10)

    def forward(self, x):
        x = x.view(x.size(0), -1)
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        x = self.fc3(x)
        return x


# -------------------------------
# DATA
# -------------------------------
transform = transforms.Compose([transforms.ToTensor()])

trainset = torchvision.datasets.CIFAR10(
    root='./data', train=True, download=True, transform=transform
)
trainloader = torch.utils.data.DataLoader(trainset, batch_size=64, shuffle=True)

testset = torchvision.datasets.CIFAR10(
    root='./data', train=False, download=True, transform=transform
)
testloader = torch.utils.data.DataLoader(testset, batch_size=64)


# -------------------------------
# SPARSITY LOSS (STRONGER)
# -------------------------------
def sparsity_loss(model):
    loss = 0
    all_gates = []

    for module in model.modules():
        if isinstance(module, PrunableLinear):
            gates = torch.sigmoid(module.gate_scores)
            loss += torch.mean(gates ** 2)   # stronger pruning
            all_gates.append(gates.view(-1))

    return loss, torch.cat(all_gates)


# -------------------------------
# TRAIN FUNCTION
# -------------------------------
def train_model(lambda_reg):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Net().to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    print(f"\nTraining with lambda = {lambda_reg}")

    for epoch in range(3):
        for i, (inputs, labels) in enumerate(trainloader):
            inputs, labels = inputs.to(device), labels.to(device)

            outputs = model(inputs)
            s_loss, _ = sparsity_loss(model)
            loss = criterion(outputs, labels) + lambda_reg * s_loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            if i % 200 == 0:
                print(f"Epoch {epoch}, Batch {i}, Loss: {loss.item()}")

            if i > 300:  # speed control
                break

    return model


# -------------------------------
# EVALUATION
# -------------------------------
def evaluate(model):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    correct, total = 0, 0

    with torch.no_grad():
        for inputs, labels in testloader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, predicted = torch.max(outputs, 1)

            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    accuracy = 100 * correct / total

    total_weights = 0
    zero_weights = 0
    all_gates = []

    for module in model.modules():
        if isinstance(module, PrunableLinear):
            gates = torch.sigmoid(module.gate_scores)

            total_weights += gates.numel()
            zero_weights += (gates < 0.1).sum().item()  # relaxed threshold
            all_gates.append(gates.view(-1))

    sparsity = 100 * zero_weights / total_weights

    all_gates = torch.cat(all_gates).detach().cpu().numpy()

    return accuracy, sparsity, all_gates


# -------------------------------
# RUN EXPERIMENTS
# -------------------------------
lambdas = [0.1, 1.0, 5.0]
results = []

for lam in lambdas:
    model = train_model(lam)
    acc, sp, gates = evaluate(model)

    results.append((lam, acc, sp))

    # -------------------------------
    # SHOW GRAPH (ONE BY ONE)
    # -------------------------------
    plt.figure()
    plt.hist(gates, bins=50)
    plt.title(f"Gate Distribution (lambda={lam})")
    plt.xlabel("Gate Values")
    plt.ylabel("Frequency")

    print(f"\nShowing graph for lambda = {lam}")
    plt.show()   # pauses until you close

    print(f"Done for lambda {lam}")


# -------------------------------
# FINAL RESULTS
# -------------------------------
print("\nFinal Results:")
for r in results:
    print(f"Lambda={r[0]} | Accuracy={r[1]:.2f}% | Sparsity={r[2]:.2f}%")