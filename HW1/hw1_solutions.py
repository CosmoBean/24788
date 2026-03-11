# HW1 Solutions - Logic Gates with MLP
# Simple student-style code

import torch
from typing import Sequence

# =============================================================================
# MLP Class Implementation
# =============================================================================

class MLP(torch.nn.Module):

    def __init__(
            self,
            in_dim: int,
            out_dim: int,
            hidden_dims: Sequence[int],
            ):
        super().__init__()
        """
        Creates a ModuleList of Linear layers.
        """
        self.layers = torch.nn.ModuleList()
        
        # Build layers based on hidden_dims
        dims = [in_dim] + list(hidden_dims) + [out_dim]
        for i in range(len(dims) - 1):
            self.layers.append(torch.nn.Linear(dims[i], dims[i+1]))
    
    def forward(
            self,
            x: torch.BoolTensor,
            ) -> torch.BoolTensor:
        """
        Forward pass: linear layer + step activation for each layer.
        Step function: returns 1 if input > 0, else 0.
        """
        h = x.float()  # Convert bool to float
        for layer in self.layers:
            h = layer(h)
            h = torch.heaviside(h, torch.zeros_like(h))  # Step function
        return h.bool()


# =============================================================================
# AND Gate
# Truth table:
# A=0, B=0 -> 0
# A=0, B=1 -> 0
# A=1, B=0 -> 0
# A=1, B=1 -> 1
#
# Solution: w1*A + w2*B + bias > 0 when A=1 AND B=1
# Use: w1=1, w2=1, bias=-1.5
# Then: 1+1-1.5 = 0.5 > 0 (only True case)
# =============================================================================

mlp_and_config = dict(
    in_dim = 2,
    out_dim = 1,
    hidden_dims = []  # No hidden layers needed
)

mlp_and = MLP(**mlp_and_config)

# Set weights and bias for AND gate
mlp_and.layers[0].weight.data = torch.tensor([[1.0, 1.0]])
mlp_and.layers[0].bias.data = torch.tensor([-1.5])


# =============================================================================
# OR Gate
# Truth table:
# A=0, B=0 -> 0
# A=0, B=1 -> 1
# A=1, B=0 -> 1
# A=1, B=1 -> 1
#
# Solution: w1*A + w2*B + bias > 0 when A=1 OR B=1
# Use: w1=1, w2=1, bias=-0.5
# Then: 0+0-0.5 = -0.5 < 0 (False), 1+0-0.5 = 0.5 > 0 (True), etc.
# =============================================================================

mlp_or_config = dict(
    in_dim = 2,
    out_dim = 1,
    hidden_dims = []  # No hidden layers needed
)

mlp_or = MLP(**mlp_or_config)

# Set weights and bias for OR gate
mlp_or.layers[0].weight.data = torch.tensor([[1.0, 1.0]])
mlp_or.layers[0].bias.data = torch.tensor([-0.5])


# =============================================================================
# XOR Gate
# Truth table:
# A=0, B=0 -> 0
# A=0, B=1 -> 1
# A=1, B=0 -> 1
# A=1, B=1 -> 0
#
# XOR is NOT linearly separable, so we need a hidden layer.
# XOR = (A OR B) AND NOT(A AND B)
# Or equivalently: XOR = (A AND NOT B) OR (NOT A AND B)
#
# Hidden layer with 2 neurons:
# h1 = step(A - B - 0.5) -> 1 when A=1, B=0
# h2 = step(-A + B - 0.5) -> 1 when A=0, B=1
# Output = step(h1 + h2 - 0.5) -> OR of h1 and h2
# =============================================================================

mlp_xor_config = dict(
    in_dim = 2,
    out_dim = 1,
    hidden_dims = [2]  # One hidden layer with 2 neurons
)

mlp_xor = MLP(**mlp_xor_config)

# Hidden layer: detecting (A and not B) and (not A and B)
mlp_xor.layers[0].weight.data = torch.tensor([[1.0, -1.0],   # h1: A - B
                                               [-1.0, 1.0]])  # h2: B - A
mlp_xor.layers[0].bias.data = torch.tensor([-0.5, -0.5])

# Output layer: OR of h1 and h2
mlp_xor.layers[1].weight.data = torch.tensor([[1.0, 1.0]])
mlp_xor.layers[1].bias.data = torch.tensor([-0.5])


# =============================================================================
# XNOR Gate
# Truth table:
# A=0, B=0 -> 1
# A=0, B=1 -> 0
# A=1, B=0 -> 0
# A=1, B=1 -> 1
#
# XNOR is also NOT linearly separable, need hidden layer.
# XNOR = NOT XOR = (A AND B) OR (NOT A AND NOT B)
#
# Hidden layer with 2 neurons:
# h1 = step(A + B - 1.5) -> 1 when A=1 AND B=1
# h2 = step(-A - B + 0.5) -> 1 when A=0 AND B=0
# Output = step(h1 + h2 - 0.5) -> OR of h1 and h2
# =============================================================================

mlp_xnor_config = dict(
    in_dim = 2,
    out_dim = 1,
    hidden_dims = [2]  # One hidden layer with 2 neurons
)

mlp_xnor = MLP(**mlp_xnor_config)

# Hidden layer: detecting (A and B) and (not A and not B)
mlp_xnor.layers[0].weight.data = torch.tensor([[1.0, 1.0],    # h1: A + B (AND)
                                                [-1.0, -1.0]]) # h2: -A - B (NOR)
mlp_xnor.layers[0].bias.data = torch.tensor([-1.5, 0.5])

# Output layer: OR of h1 and h2
mlp_xnor.layers[1].weight.data = torch.tensor([[1.0, 1.0]])
mlp_xnor.layers[1].bias.data = torch.tensor([-0.5])


# =============================================================================
# Testing code
# =============================================================================

if __name__ == '__main__':
    # Create test inputs
    test_inputs = torch.tensor([[False, False],
                                 [False, True],
                                 [True, False],
                                 [True, True]])
    
    print("Test Inputs:")
    print(test_inputs)
    print()
    
    # Test AND
    print("AND Gate:")
    print(f"  Expected: [False, False, False, True]")
    print(f"  Got:      {mlp_and(test_inputs).squeeze().tolist()}")
    print()
    
    # Test OR
    print("OR Gate:")
    print(f"  Expected: [False, True, True, True]")
    print(f"  Got:      {mlp_or(test_inputs).squeeze().tolist()}")
    print()
    
    # Test XOR
    print("XOR Gate:")
    print(f"  Expected: [False, True, True, False]")
    print(f"  Got:      {mlp_xor(test_inputs).squeeze().tolist()}")
    print()
    
    # Test XNOR
    print("XNOR Gate:")
    print(f"  Expected: [True, False, False, True]")
    print(f"  Got:      {mlp_xnor(test_inputs).squeeze().tolist()}")
