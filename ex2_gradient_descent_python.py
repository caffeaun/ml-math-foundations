"""
╔══════════════════════════════════════════════════════════════╗
║  Exercise 2: Gradient Descent from Scratch (Python)         ║
║  Topic: Calculus — Derivative, Gradient, Optimization       ║
╚══════════════════════════════════════════════════════════════╝

📖 BACKGROUND
=============
Gradient Descent คือวิธีที่ AI หาจุดต่ำสุดของ Loss Function
เหมือนหลับตาเดินลงเขา — คลำดูว่าทิศไหนชันที่สุด แล้วก้าวไปทิศนั้น

📐 MATH
=======
สูตร Gradient Descent:
  θ_new = θ_old − lr × ∇f(θ_old)
  
  θ   = ตำแหน่งปัจจุบัน (weight)
  lr  = learning rate (ขนาดก้าว)
  ∇f  = gradient (ทิศทางที่ f เพิ่มเร็วที่สุด)
  −∇f = ทิศตรงข้าม (ลงเขา)

Derivative ที่ใช้:
  f(x) = x² − 4x + 4    →  f'(x) = 2x − 4    (Power Rule)
  จุดต่ำสุด: f'(x)=0 → x=2, f(2)=0

🎯 EXERCISES
============
1. 1D Gradient Descent: หา x ที่ f(x) = x²−4x+4 ต่ำสุด
2. เปรียบเทียบ learning rate: เล็กเกิน, พอดี, ใหญ่เกิน
3. 2D Gradient Descent: f(x,y) = x² + 2y² (ใช้ Partial Derivative)
"""


# ================================================================
# Part 1: 1D Gradient Descent
# ================================================================

def f(x):
    """
    ฟังก์ชันโจทย์: f(x) = x² − 4x + 4
    
    รูปร่าง: พาราโบลาเปิดขึ้น จุดต่ำสุดอยู่ที่ x = 2
    """
    return x**2 - 4*x + 4


def f_prime(x):
    """
    Derivative ของ f (หามือด้วย Power Rule):
    
    f(x)  = x² − 4x + 4
    f'(x) = 2x − 4
    
    ขั้นตอน:
      x²  → 2x    (Power Rule: เลขยกกำลังลงมาข้างหน้า กำลังลด 1)
      -4x → -4    (Power Rule: x¹ → 1)
      4   → 0     (ค่าคงที่ → 0)
    """
    return 2*x - 4


def gradient_descent_1d(x_start, lr, epochs):
    """
    1D Gradient Descent
    
    ทำซ้ำทุกรอบ:
      ขั้น 1: หา gradient f'(x) ณ ตำแหน่งปัจจุบัน
      ขั้น 2: ขยับ x ไปตรงข้าม gradient → x_new = x − lr × f'(x)
    
    Parameters:
      x_start = จุดเริ่มต้น
      lr      = learning rate (ขนาดก้าว)
      epochs  = จำนวนรอบ
    """
    x = x_start
    history = []
    
    for i in range(epochs):
        # ขั้น 1: คำนวณ gradient ณ จุดปัจจุบัน
        grad = f_prime(x)
        
        # บันทึกประวัติ
        history.append({
            "epoch": i,
            "x": x,
            "f(x)": f(x),
            "grad": grad,
        })
        
        # ขั้น 2: ขยับ x ไปตรงข้าม gradient
        x = x - lr * grad
    
    return x, f(x), history


# ================================================================
# Part 2: 2D Gradient Descent (ใช้ Partial Derivative)
# ================================================================

def f_2d(x, y):
    """
    2D ฟังก์ชัน: f(x, y) = x² + 2y²
    จุดต่ำสุด: (0, 0), f = 0
    """
    return x**2 + 2*y**2


def grad_2d(x, y):
    """
    Gradient ของ f(x, y) = x² + 2y²
    
    ∂f/∂x = 2x   (มอง y เป็นค่าคงที่ → 2y² หายไป)
    ∂f/∂y = 4y   (มอง x เป็นค่าคงที่ → x² หายไป)
    
    ∇f = (∂f/∂x, ∂f/∂y) = (2x, 4y)
    """
    return (2*x, 4*y)


def gradient_descent_2d(x_start, y_start, lr, epochs):
    """
    2D Gradient Descent — เหมือน 1D แต่ทำทีละตัวแปร
    
    ทุกรอบ:
      ขั้น 1: หา gradient ∇f = (∂f/∂x, ∂f/∂y)
      ขั้น 2: ขยับทั้ง x และ y ไปตรงข้าม gradient
        x_new = x − lr × ∂f/∂x
        y_new = y − lr × ∂f/∂y
    """
    x, y = x_start, y_start
    history = []
    
    for i in range(epochs):
        # ขั้น 1: หา gradient
        gx, gy = grad_2d(x, y)
        history.append({"epoch": i, "x": x, "y": y, "f": f_2d(x, y)})
        
        # ขั้น 2: ขยับทั้ง x และ y
        x = x - lr * gx
        y = y - lr * gy
    
    return x, y, f_2d(x, y), history


# ================================================================
# Tests
# ================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("  Exercise 2: Gradient Descent from Scratch")
    print("  f(x) = x² − 4x + 4,  f'(x) = 2x − 4")
    print("  จุดต่ำสุดจริง: x = 2, f(2) = 0")
    print("=" * 60)
    
    # --- Test 1: Basic Gradient Descent ---
    print("\n--- Test 1: x_start=10, lr=0.1, 50 epochs ---")
    x_min, f_min, history = gradient_descent_1d(x_start=10, lr=0.1, epochs=50)
    
    print(f"  {'Epoch':>5}  {'x':>10}  {'f(x)':>10}  {'grad':>10}")
    print("  " + "-" * 42)
    for h in history[:8]:
        print(f"  {h['epoch']:>5}  {h['x']:>10.4f}  {h['f(x)']:>10.4f}  {h['grad']:>10.4f}")
    print(f"  {'...':>5}")
    h = history[-1]
    print(f"  {h['epoch']:>5}  {h['x']:>10.4f}  {h['f(x)']:>10.4f}  {h['grad']:>10.4f}")
    print(f"\n  Result: x = {x_min:.6f}, f(x) = {f_min:.8f}")
    assert abs(x_min - 2.0) < 0.01, f"Expected ~2.0, got {x_min}"
    print("  ✅ Converged to x ≈ 2!")
    
    # --- Test 2: Learning Rate Comparison ---
    print("\n--- Test 2: Learning Rate Comparison ---")
    print("  เปรียบเทียบผลกระทบของ lr ต่างๆ (50 epochs)\n")
    for lr in [0.01, 0.1, 0.5, 0.9]:
        x_min, f_min, _ = gradient_descent_1d(x_start=10, lr=lr, epochs=50)
        status = "✅" if abs(x_min - 2.0) < 0.1 else "⚠️ ช้าเกินไป"
        print(f"  lr={lr:<5}  →  x={x_min:>8.4f},  f(x)={f_min:>10.6f}  {status}")
    
    # --- Test 3: lr ใหญ่เกินไป (Diverge!) ---
    print("\n--- Test 3: lr=1.1 (ใหญ่เกินไป!) ---")
    x_min, f_min, history = gradient_descent_1d(x_start=10, lr=1.1, epochs=8)
    for h in history:
        print(f"  Epoch {h['epoch']:>2}: x={h['x']:>10.1f}, f(x)={h['f(x)']:>10.1f}")
    print("  ❌ Diverge! ค่ากระเด้งไปมา ไม่ลู่เข้า")
    
    # --- Test 4: 2D Gradient Descent ---
    print("\n--- Test 4: 2D — f(x,y) = x² + 2y² ---")
    print("  จุดต่ำสุด: (0, 0), f = 0\n")
    x, y, f_val, history = gradient_descent_2d(8.0, 5.0, lr=0.1, epochs=30)
    
    print(f"  {'Epoch':>5}  {'x':>8}  {'y':>8}  {'f(x,y)':>10}")
    print("  " + "-" * 35)
    for h in history[:6]:
        print(f"  {h['epoch']:>5}  {h['x']:>8.4f}  {h['y']:>8.4f}  {h['f']:>10.4f}")
    print(f"  {'...':>5}")
    print(f"  {'Final':>5}  {x:>8.4f}  {y:>8.4f}  {f_val:>10.4f}")
    
    assert abs(x) < 0.5 and abs(y) < 0.5, "Should converge near (0,0)"
    print("  ✅ Converged near (0, 0)!")
    
    print("\n" + "=" * 60)
    print("  All tests passed! 🎉")
    print("=" * 60)
