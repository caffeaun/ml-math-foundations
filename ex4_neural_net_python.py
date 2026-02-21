"""
╔══════════════════════════════════════════════════════════════╗
║  Exercise 4: Neural Network with Backpropagation (Python)   ║
║  Topic: All — Linear Algebra + Calculus + Probability       ║
╚══════════════════════════════════════════════════════════════╝

📖 BACKGROUND
=============
นี่คือ Exercise ที่รวมทุกอย่างที่เรียนมา:
  - Matrix Multiplication (Linear Algebra)  → Forward pass
  - Chain Rule (Calculus)                   → Backpropagation
  - Softmax + Cross-Entropy (Probability)   → Output + Loss

Architecture:
  Input(2) → [W1, b1] → ReLU → [W2, b2] → Softmax → Cross-Entropy

📐 MATH
=======
Forward Pass (ส่งข้อมูลผ่าน network):
  Z1 = X·W1 + b1           (Linear: Matrix Multiplication)
  A1 = ReLU(Z1)             (Activation: max(0, z))
  Z2 = A1·W2 + b2           (Linear: Matrix Multiplication)
  A2 = Softmax(Z2)          (Output: Probability)
  Loss = CrossEntropy(Y, A2) (วัดความผิดพลาด)

Backward Pass (Chain Rule ย้อนกลับ):
  dZ2 = A2 − Y              (Softmax + CE shortcut)
  dW2 = A1ᵀ · dZ2 / n       (Chain Rule: ∂Loss/∂W2)
  db2 = mean(dZ2)            (Chain Rule: ∂Loss/∂b2)
  dA1 = dZ2 · W2ᵀ           (Chain Rule: ส่ง error กลับ)
  dZ1 = dA1 ⊙ ReLU'(Z1)    (Chain Rule: ผ่าน activation)
  dW1 = Xᵀ · dZ1 / n        (Chain Rule: ∂Loss/∂W1)
  db1 = mean(dZ1)            (Chain Rule: ∂Loss/∂b1)

Update (Gradient Descent):
  W = W − lr × dW
  b = b − lr × db

🎯 EXERCISES
============
1. Implement all matrix helpers (no NumPy!)
2. Implement forward pass
3. Implement backward pass (backpropagation)
4. Train on XOR and Circle datasets
"""

import math
import random


# ================================================================
# Part 1: Matrix Operations (from Exercise 1)
# ================================================================

def mat_mul(A, B):
    """Matrix multiplication A(m,n) × B(n,p) → C(m,p)"""
    m, n, p = len(A), len(A[0]), len(B[0])
    if len(B) != n:
        raise ValueError(f"Shape mismatch: ({m},{n}) × ({len(B)},{p})")
    C = [[0]*p for _ in range(m)]
    for i in range(m):
        for j in range(p):
            for k in range(n):
                C[i][j] += A[i][k] * B[k][j]
    return C


def mat_transpose(A):
    """สลับแถว ↔ คอลัมน์"""
    return [[A[i][j] for i in range(len(A))] for j in range(len(A[0]))]


def mat_sub(A, B):
    """Element-wise subtraction: A − B"""
    return [[A[i][j] - B[i][j] for j in range(len(A[0]))] for i in range(len(A))]


def scalar_mul(s, A):
    """Scalar × Matrix"""
    return [[s * A[i][j] for j in range(len(A[0]))] for i in range(len(A))]


def elem_mul(A, B):
    """Element-wise multiplication (Hadamard product): A ⊙ B"""
    return [[A[i][j] * B[i][j] for j in range(len(A[0]))] for i in range(len(A))]


def vec_add_to_rows(A, b):
    """Add bias vector b to each row of A (broadcasting)"""
    return [[A[i][j] + b[0][j] for j in range(len(A[0]))] for i in range(len(A))]


# ================================================================
# Part 2: Activation Functions
# ================================================================

def relu(Z):
    """
    ReLU Activation: max(0, x)
    
    ถ้า x > 0 → คงเดิม
    ถ้า x ≤ 0 → เป็น 0
    
    ทำไมต้องมี?
    ถ้าไม่มี activation ทุก layer จะเป็นแค่ Linear → 
    หลาย layer ก็เหมือน 1 layer (คูณเมทริกซ์กี่ทีก็ยังเป็น linear)
    ReLU ทำให้ network เรียนรู้ non-linear patterns ได้
    """
    return [[max(0, Z[i][j]) for j in range(len(Z[0]))] for i in range(len(Z))]


def relu_derivative(Z):
    """
    Derivative ของ ReLU (สำหรับ Backpropagation):
    
    ถ้า x > 0 → derivative = 1  (ส่ง gradient ผ่าน)
    ถ้า x ≤ 0 → derivative = 0  (บล็อก gradient)
    """
    return [[1 if Z[i][j] > 0 else 0 for j in range(len(Z[0]))] for i in range(len(Z))]


# ================================================================
# Part 3: Softmax + Cross-Entropy (from Exercise 3)
# ================================================================

def softmax(Z):
    """Softmax ทีละแถว (batch)"""
    result = []
    for row in Z:
        max_z = max(row)
        exp_z = [math.exp(z - max_z) for z in row]
        sum_exp = sum(exp_z)
        result.append([e / sum_exp for e in exp_z])
    return result


def cross_entropy(Y_true, Y_pred):
    """Cross-Entropy Loss เฉลี่ยทั้ง batch"""
    eps = 1e-15
    n = len(Y_true)
    total = 0
    for i in range(n):
        for j in range(len(Y_true[0])):
            total += -Y_true[i][j] * math.log(Y_pred[i][j] + eps)
    return total / n


# ================================================================
# Part 4: Neural Network
# ================================================================

class NeuralNet:
    """
    2-Layer Neural Network
    
    Architecture:
      Input(input_size) → Hidden(hidden_size, ReLU) → Output(output_size, Softmax)
    """
    
    def __init__(self, input_size, hidden_size, output_size):
        """
        สร้าง network พร้อม random weights (Xavier initialization)
        
        Xavier: scale = √(1/n_in) ทำให้ gradient ไม่ระเบิดหรือหายไป
        """
        random.seed(42)
        s1 = (1 / input_size) ** 0.5
        s2 = (1 / hidden_size) ** 0.5
        
        # Layer 1 weights: input → hidden
        self.W1 = [[random.gauss(0, s1) for _ in range(hidden_size)]
                    for _ in range(input_size)]
        self.b1 = [[0.0] * hidden_size]
        
        # Layer 2 weights: hidden → output
        self.W2 = [[random.gauss(0, s2) for _ in range(output_size)]
                    for _ in range(hidden_size)]
        self.b2 = [[0.0] * output_size]
    
    def forward(self, X):
        """
        Forward Pass: ส่งข้อมูลผ่าน network
        
        ขั้น 1: Z1 = X·W1 + b1      (Linear transformation)
        ขั้น 2: A1 = ReLU(Z1)        (Non-linear activation)
        ขั้น 3: Z2 = A1·W2 + b2      (Linear transformation)
        ขั้น 4: A2 = Softmax(Z2)      (Output probabilities)
        
        เก็บค่าระหว่างทาง (Z1, A1, Z2, A2) สำหรับ backward
        """
        # Layer 1: X → Hidden
        self.Z1 = vec_add_to_rows(mat_mul(X, self.W1), self.b1)
        self.A1 = relu(self.Z1)
        
        # Layer 2: Hidden → Output
        self.Z2 = vec_add_to_rows(mat_mul(self.A1, self.W2), self.b2)
        self.A2 = softmax(self.Z2)
        
        return self.A2
    
    def backward(self, X, Y_true, lr):
        """
        Backward Pass (Backpropagation): Chain Rule ย้อนกลับจาก Loss
        
        ทุกขั้นคือ Chain Rule: ∂Loss/∂W = ∂Loss/∂Z × ∂Z/∂W
        
        Layer 2 (output):
          ขั้น 1: dZ2 = A2 − Y      ← Softmax+CE derivative (shortcut!)
          ขั้น 2: dW2 = A1ᵀ · dZ2   ← ∂Loss/∂W2
          ขั้น 3: db2 = mean(dZ2)    ← ∂Loss/∂b2
        
        Layer 1 (hidden — ต้องส่ง error กลับผ่าน W2):
          ขั้น 4: dA1 = dZ2 · W2ᵀ     ← Chain Rule: ส่ง error กลับ
          ขั้น 5: dZ1 = dA1 ⊙ ReLU'   ← Chain Rule: ผ่าน activation
          ขั้น 6: dW1 = Xᵀ · dZ1      ← ∂Loss/∂W1
          ขั้น 7: db1 = mean(dZ1)      ← ∂Loss/∂b1
        
        Update:
          ขั้น 8: W = W − lr × dW     ← Gradient Descent!
        """
        n = len(X)
        
        # ---- Layer 2 Gradients ----
        # ขั้น 1: dZ2 = A2 − Y (Softmax + Cross-Entropy derivative shortcut)
        #   ที่ไม่ต้องหา derivative แยก เพราะ d(CE(Softmax(z)))/dz = Softmax(z) − y
        dZ2 = mat_sub(self.A2, Y_true)
        
        # ขั้น 2: dW2 = A1ᵀ · dZ2 / n (เฉลี่ยทั้ง batch)
        dW2 = scalar_mul(1/n, mat_mul(mat_transpose(self.A1), dZ2))
        
        # ขั้น 3: db2 = mean of dZ2 across batch
        db2 = [[sum(dZ2[i][j] for i in range(n)) / n for j in range(len(dZ2[0]))]]
        
        # ---- Layer 1 Gradients (Chain Rule ย้อนกลับ!) ----
        # ขั้น 4: dA1 = dZ2 · W2ᵀ (ส่ง error กลับผ่าน weights)
        dA1 = mat_mul(dZ2, mat_transpose(self.W2))
        
        # ขั้น 5: dZ1 = dA1 ⊙ ReLU'(Z1) (ผ่าน activation derivative)
        #   ⊙ = element-wise multiply — gradient ผ่านเฉพาะจุดที่ ReLU เปิด (Z1>0)
        dZ1 = elem_mul(dA1, relu_derivative(self.Z1))
        
        # ขั้น 6: dW1 = Xᵀ · dZ1 / n
        dW1 = scalar_mul(1/n, mat_mul(mat_transpose(X), dZ1))
        
        # ขั้น 7: db1 = mean of dZ1
        db1 = [[sum(dZ1[i][j] for i in range(n)) / n for j in range(len(dZ1[0]))]]
        
        # ---- ขั้น 8: Update Weights (Gradient Descent) ----
        self.W2 = mat_sub(self.W2, scalar_mul(lr, dW2))
        self.b2 = mat_sub(self.b2, scalar_mul(lr, db2))
        self.W1 = mat_sub(self.W1, scalar_mul(lr, dW1))
        self.b1 = mat_sub(self.b1, scalar_mul(lr, db1))
    
    def predict(self, X):
        """ทำนาย class (เลือกช่องที่ probability สูงสุด)"""
        probs = self.forward(X)
        return [row.index(max(row)) for row in probs]
    
    def accuracy(self, X, Y):
        """คำนวณ accuracy"""
        preds = self.predict(X)
        true_labels = [row.index(max(row)) for row in Y]
        return sum(p == t for p, t in zip(preds, true_labels)) / len(Y)
    
    def train(self, X, Y, lr, epochs, print_every=100):
        """
        Training Loop: Forward → Loss → Backward → Update → Repeat
        """
        for epoch in range(epochs + 1):
            Y_pred = self.forward(X)
            loss = cross_entropy(Y, Y_pred)
            self.backward(X, Y, lr)
            
            if epoch % print_every == 0 or epoch == epochs:
                acc = self.accuracy(X, Y)
                print(f"  Epoch {epoch:>4}: Loss={loss:.4f}, Acc={acc:.0%}")


# ================================================================
# Tests
# ================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("  Exercise 4: Neural Network with Backpropagation")
    print("  Input(2) → Hidden(ReLU) → Output(Softmax)")
    print("=" * 60)

    # --- Test 1: XOR Problem ---
    print("\n--- Test 1: XOR Problem ---")
    print("  (0,0)→0  (0,1)→1  (1,0)→1  (1,1)→0\n")
    
    X = [[0, 0], [0, 1], [1, 0], [1, 1]]
    Y = [[1, 0], [0, 1], [0, 1], [1, 0]]  # one-hot
    
    nn = NeuralNet(input_size=2, hidden_size=4, output_size=2)
    nn.train(X, Y, lr=1.0, epochs=1000, print_every=200)
    
    print("\n  Predictions:")
    probs = nn.forward(X)
    for x, y, p in zip(X, Y, probs):
        pred = p.index(max(p))
        true = y.index(max(y))
        print(f"    {x} → pred={pred} (prob={p[pred]:.3f}) true={true} {'✅' if pred==true else '❌'}")

    # --- Test 2: Loss ลดลงจริง ---
    print("\n--- Test 2: Gradient ทำให้ Loss ลดลง ---")
    nn2 = NeuralNet(2, 3, 2)
    loss_before = cross_entropy(Y, nn2.forward(X))
    for _ in range(10):
        nn2.forward(X)
        nn2.backward(X, Y, lr=0.5)
    loss_after = cross_entropy(Y, nn2.forward(X))
    print(f"  Before: {loss_before:.4f}")
    print(f"  After:  {loss_after:.4f}")
    assert loss_after < loss_before, "Loss should decrease!"
    print(f"  ✅ Loss ลดลง!")

    # --- Test 3: Circle Dataset ---
    print("\n--- Test 3: Circle Dataset ---")
    print("  จุดใกล้ (0,0) → class 0,  จุดไกล → class 1\n")
    
    random.seed(123)
    X_c, Y_c = [], []
    for _ in range(50):
        # Class 0: วงใน
        r = random.uniform(0, 0.8)
        t = random.uniform(0, 2 * math.pi)
        X_c.append([r * math.cos(t), r * math.sin(t)])
        Y_c.append([1, 0])
        # Class 1: วงนอก
        r = random.uniform(1.2, 2.0)
        t = random.uniform(0, 2 * math.pi)
        X_c.append([r * math.cos(t), r * math.sin(t)])
        Y_c.append([0, 1])
    
    nn3 = NeuralNet(input_size=2, hidden_size=8, output_size=2)
    nn3.train(X_c, Y_c, lr=0.5, epochs=2000, print_every=500)
    
    final_acc = nn3.accuracy(X_c, Y_c)
    assert final_acc > 0.9, f"Expected >90%, got {final_acc:.0%}"
    print(f"\n  ✅ Final accuracy: {final_acc:.0%}")

    print("\n" + "=" * 60)
    print("  All tests passed! 🎉")
    print("=" * 60)
