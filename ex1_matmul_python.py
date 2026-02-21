"""
╔══════════════════════════════════════════════════════════════╗
║  Exercise 1: Matrix Multiplication from Scratch (Python)    ║
║  Topic: Linear Algebra — Matrix Multiplication              ║
╚══════════════════════════════════════════════════════════════╝

📖 BACKGROUND
=============
Matrix Multiplication คือพื้นฐานที่สุดของ AI — ทุก layer ใน Neural Network
คือการคูณเมทริกซ์ GPU ถูกสร้างมาเพื่อทำสิ่งนี้โดยเฉพาะ

📐 MATH
=======
A(m, n) × B(n, p) = C(m, p)

กฎ:
  - ด้านในต้องเท่ากัน (n == n)
  - ด้านนอกเป็นผลลัพธ์ (m, p)
  - C[i][j] = แถว i ของ A · คอลัมน์ j ของ B  (Dot Product)
  - ถ้าด้านในไม่เท่า → Error!

ตัวอย่าง:
  A = | 1  2 |    B = | 5  6 |
      | 3  4 |        | 7  8 |

  C[0][0] = 1×5 + 2×7 = 19    C[0][1] = 1×6 + 2×8 = 22
  C[1][0] = 3×5 + 4×7 = 43    C[1][1] = 3×6 + 4×8 = 50

N-Dimensional Tensor:
  คูณเกิดที่ 2 มิติสุดท้ายเสมอ มิติข้างหน้าเป็น batch
  (B, m, n) × (B, n, p) → (B, m, p)

🎯 EXERCISES
============
1. Implement mat_shape, mat_transpose, mat_mul (2D)
2. Implement tensor_shape, tensor_mul (N-dimensional)
3. Verify with NumPy
"""


# ================================================================
# Part 1: 2D Matrix Multiplication
# ================================================================

def mat_shape(A):
    """
    หา shape ของเมทริกซ์ 2D
    
    A = [[1,2,3], [4,5,6]]  →  (2, 3)  = 2 แถว, 3 คอลัมน์
    """
    rows = len(A)          # จำนวนแถว = จำนวนลิสต์ข้างใน
    cols = len(A[0])       # จำนวนคอลัมน์ = ความยาวลิสต์ข้างใน
    return (rows, cols)


def mat_transpose(A):
    """
    สลับแถว ↔ คอลัมน์
    
    A = | 1  2  3 |    Aᵀ = | 1  4 |
        | 4  5  6 |         | 2  5 |
                              | 3  6 |
    """
    rows, cols = mat_shape(A)
    # สร้างเมทริกซ์ใหม่ที่สลับ i,j
    return [[A[i][j] for i in range(rows)] for j in range(cols)]


def mat_mul(A, B):
    """
    คูณเมทริกซ์ A × B
    
    ขั้นตอน:
      1. ตรวจสอบ shape: A(m,n) × B(n,p) — ด้านในต้องเท่ากัน
      2. สร้างเมทริกซ์ผลลัพธ์ขนาด (m, p) เติม 0
      3. วนลูป 3 ชั้น: i (แถว A), j (คอลัมน์ B), k (Dot Product)
      4. C[i][j] += A[i][k] * B[k][j]
    """
    m, n1 = mat_shape(A)
    n2, p = mat_shape(B)
    
    # ขั้น 1: ตรวจสอบ — ด้านในต้องเท่ากัน
    if n1 != n2:
        raise ValueError(f"Shape mismatch: A({m},{n1}) × B({n2},{p}) — {n1} ≠ {n2}")
    
    # ขั้น 2: สร้างผลลัพธ์ขนาด (m, p) เต็มไปด้วย 0
    C = [[0] * p for _ in range(m)]
    
    # ขั้น 3: Triple nested loop — หัวใจของ Matrix Multiplication
    for i in range(m):          # แต่ละแถวของ A
        for j in range(p):      # แต่ละคอลัมน์ของ B
            for k in range(n1): # Dot Product: แถว i · คอลัมน์ j
                C[i][j] += A[i][k] * B[k][j]
    
    return C


def mat_print(A, name="Matrix"):
    """แสดงเมทริกซ์สวยๆ"""
    print(f"  {name} {mat_shape(A)}:")
    for row in A:
        print("    [" + ", ".join(f"{x:>6.2f}" for x in row) + "]")


# ================================================================
# Part 2: N-Dimensional Tensor Multiplication
# ================================================================

def tensor_shape(A):
    """
    หา shape ของ tensor กี่มิติก็ได้ (recursive)
    
    2D: [[1,2],[3,4]]           → (2, 2)
    3D: [[[1,2],[3,4]], ...]    → (batch, 2, 2)
    4D: [[[[1,2],...],...],...]  → (batch, heads, 2, 2)
    """
    if isinstance(A, (int, float)):
        return ()                           # scalar → ไม่มีมิติ
    return (len(A),) + tensor_shape(A[0])   # recursive: มิตินี้ + มิติข้างใน


def tensor_mul(A, B):
    """
    คูณ tensor N มิติ (recursive)
    
    หลักการ:
      - ถ้า 2D → ใช้ mat_mul ปกติ (base case)
      - ถ้า >2D → วน batch dimension แล้ว recursive ลงไป
    
    ตัวอย่าง 3D: (2, 3, 4) × (2, 4, 5) → (2, 3, 5)
      batch 0: A[0](3,4) × B[0](4,5) → C[0](3,5)
      batch 1: A[1](3,4) × B[1](4,5) → C[1](3,5)
    """
    shape_a = tensor_shape(A)
    shape_b = tensor_shape(B)
    
    # Base case: 2D → คูณเมทริกซ์ปกติ
    if len(shape_a) == 2:
        return mat_mul(A, B)
    
    # Recursive: >2D → วน batch dimension แล้วเรียกตัวเองลงไป
    if len(A) != len(B):
        raise ValueError(f"Batch mismatch: {len(A)} ≠ {len(B)}")
    
    return [tensor_mul(A[i], B[i]) for i in range(len(A))]


# ================================================================
# Tests
# ================================================================

if __name__ == "__main__":
    import numpy as np
    
    print("=" * 60)
    print("  Exercise 1: Matrix Multiplication from Scratch")
    print("=" * 60)
    
    # --- Test 1: 2×2 × 2×2 ---
    print("\n--- Test 1: Basic 2×2 ---")
    A = [[1, 2], [3, 4]]
    B = [[5, 6], [7, 8]]
    C = mat_mul(A, B)
    mat_print(A, "A")
    mat_print(B, "B")
    mat_print(C, "A×B")
    
    # Verify with NumPy
    C_np = np.array(A) @ np.array(B)
    assert np.allclose(C, C_np), "FAILED!"
    print("  ✅ Matches NumPy!")
    
    # --- Test 2: Different shapes 2×3 × 3×2 ---
    print("\n--- Test 2: (2,3) × (3,2) ---")
    A = [[1, 2, 3], [4, 5, 6]]
    B = [[7, 8], [9, 10], [11, 12]]
    C = mat_mul(A, B)
    mat_print(C, "A×B")
    assert np.allclose(C, np.array(A) @ np.array(B)), "FAILED!"
    print("  ✅ Matches NumPy!")
    
    # --- Test 3: Transpose property (AB)ᵀ = BᵀAᵀ ---
    print("\n--- Test 3: (AB)ᵀ = BᵀAᵀ ---")
    A = [[1, 2], [3, 4]]
    B = [[5, 6], [7, 8]]
    AB_T = mat_transpose(mat_mul(A, B))
    BtAt = mat_mul(mat_transpose(B), mat_transpose(A))
    assert AB_T == BtAt, "FAILED!"
    print("  ✅ (AB)ᵀ = BᵀAᵀ verified!")
    
    # --- Test 4: Shape mismatch error ---
    print("\n--- Test 4: Shape mismatch ---")
    try:
        mat_mul([[1, 2]], [[3, 4]])  # (1,2) × (1,2) → Error!
        print("  ❌ Should have raised error!")
    except ValueError as e:
        print(f"  ✅ Caught: {e}")
    
    # --- Test 5: 3D Tensor ---
    print("\n--- Test 5: 3D Tensor (2,3,4) × (2,4,2) ---")
    A_3d = [[[1,2,3,4],[5,6,7,8],[9,10,11,12]],
            [[1,0,0,1],[0,1,1,0],[1,1,0,0]]]
    B_3d = [[[1,2],[3,4],[5,6],[7,8]],
            [[1,0],[0,1],[1,1],[0,0]]]
    C_3d = tensor_mul(A_3d, B_3d)
    print(f"  Shape: {tensor_shape(A_3d)} × {tensor_shape(B_3d)} → {tensor_shape(C_3d)}")
    assert np.allclose(C_3d, np.array(A_3d) @ np.array(B_3d)), "FAILED!"
    print("  ✅ Matches NumPy!")
    
    # --- Test 6: 4D Tensor ---
    print("\n--- Test 6: 4D Tensor (2,2,3,4) × (2,2,4,2) ---")
    A_4d = [[A_3d[0], A_3d[1]], [A_3d[1], A_3d[0]]]
    B_4d = [[B_3d[0], B_3d[1]], [B_3d[1], B_3d[0]]]
    C_4d = tensor_mul(A_4d, B_4d)
    print(f"  Shape: {tensor_shape(A_4d)} × {tensor_shape(B_4d)} → {tensor_shape(C_4d)}")
    assert np.allclose(C_4d, np.array(A_4d) @ np.array(B_4d)), "FAILED!"
    print("  ✅ Matches NumPy!")
    
    print("\n" + "=" * 60)
    print("  All tests passed! 🎉")
    print("=" * 60)
