"""
╔══════════════════════════════════════════════════════════════╗
║  Exercise 3: Softmax + Cross-Entropy from Scratch (Python)  ║
║  Topic: Probability — Softmax, Cross-Entropy Loss           ║
╚══════════════════════════════════════════════════════════════╝

📖 BACKGROUND
=============
Neural Network output เป็นตัวเลขอะไรก็ได้ (บวก, ลบ, ใหญ่, เล็ก)
ต้องแปลงเป็น Probability (0-1, รวม=1) ก่อนจึงจะใช้ตัดสินใจได้

Softmax      = แปลง raw output → Probability
Cross-Entropy = วัดว่า Probability ที่ทำนาย ห่างจากคำตอบจริงแค่ไหน

📐 MATH
=======
Softmax:
  P(class_i) = eᶻⁱ / Σ(eᶻʲ)
  - ทุกค่าอยู่ 0-1
  - ทุกค่ารวม = 1
  - ค่ายิ่งใหญ่ → Probability ยิ่งสูง
  - Trick: ลบ max(z) ก่อน เพื่อกัน e^(เลขใหญ่) = overflow

Cross-Entropy:
  Loss = −Σ yᵢ × ln(ŷᵢ)
  - yᵢ = คำตอบจริง (one-hot: 1 ช่อง = 1, ที่เหลือ = 0)
  - ŷᵢ = probability ที่ AI ทำนาย
  - จริงๆ ดูแค่ช่องคำตอบจริง: Loss = −ln(ŷ ช่องจริง)
  - ŷ ใกล้ 1 → Loss ใกล้ 0 (ดี!)
  - ŷ ใกล้ 0 → Loss สูงมาก (แย่!)

🎯 EXERCISES
============
1. Implement Softmax (single vector)
2. Implement Cross-Entropy Loss
3. Full Pipeline: Raw → Softmax → Loss
"""

import math

# ================================================================
# Part 1: Softmax
# ================================================================

def softmax(z):
    """
    แปลงตัวเลขใดๆ ให้เป็น Probability Distribution
    
    ขั้นตอน:
      1. หา max(z) เพื่อกัน overflow (e ยกกำลังเลขใหญ่ = infinity)
      2. คำนวณ eᶻⁱ⁻ᵐᵃˣ สำหรับทุก i
      3. หาผลรวม Σ(eᶻ)
      4. หารแต่ละตัวด้วยผลรวม → ได้ probability
    
    Trick สำคัญ:
      Softmax(z) = Softmax(z − max(z))  ← ผลเหมือนกันทุกประการ!
      แต่ลบ max ก่อนจะทำให้ค่า e^x ไม่ระเบิด
    """
    # ขั้น 1: หา max เพื่อกัน overflow
    max_z = max(z)
    
    # ขั้น 2: e^(z - max) สำหรับทุกตัว
    exp_z = [math.exp(zi - max_z) for zi in z]
    
    # ขั้น 3: ผลรวม
    sum_exp = sum(exp_z)
    
    # ขั้น 4: หารแต่ละตัวด้วยผลรวม
    return [e / sum_exp for e in exp_z]


# ================================================================
# Part 2: Cross-Entropy Loss
# ================================================================

def cross_entropy(y_true, y_pred):
    """
    วัดว่า AI ทำนายผิดแค่ไหน
    
    ขั้นตอน:
      1. คูณ yᵢ × ln(ŷᵢ) ทุกช่อง
      2. บวกรวม แล้วติดลบ
    
    เนื่องจาก y_true เป็น one-hot (มีแค่ 1 ช่อง = 1):
      เทอมที่ y=0 → 0 × ln(ŷ) = 0 (หายไป)
      เทอมที่ y=1 → 1 × ln(ŷ) = ln(ŷ)
      ดังนั้น Loss = −ln(ŷ ของช่องคำตอบจริง)
    
    eps = 1e-15 เพื่อกัน ln(0) = -infinity
    """
    eps = 1e-15  # กัน ln(0)
    loss = 0
    for y, yp in zip(y_true, y_pred):
        loss += -y * math.log(yp + eps)
    return loss


# ================================================================
# Part 3: Helper
# ================================================================

def print_probs(labels, probs):
    """แสดง probability พร้อม bar chart"""
    for label, p in zip(labels, probs):
        bar = "█" * int(p * 40)
        print(f"    {label:>8}: {p:.4f} {bar}")


# ================================================================
# Tests
# ================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("  Exercise 3: Softmax + Cross-Entropy from Scratch")
    print("=" * 60)

    labels = ["แมว", "หมา", "กระต่าย"]

    # --- Test 1: Softmax พื้นฐาน ---
    print("\n--- Test 1: Softmax ---")
    z = [2.0, 1.0, 0.1]
    probs = softmax(z)
    print(f"  Raw output: {z}")
    print(f"  Softmax:    {[round(p, 4) for p in probs]}")
    print(f"  Sum:        {sum(probs):.6f}")
    print_probs(labels, probs)
    assert abs(sum(probs) - 1.0) < 1e-10, "Sum should be 1!"
    print("  ✅ Sum = 1!")

    # --- Test 2: Overflow protection ---
    print("\n--- Test 2: Overflow protection ---")
    z_big = [1000, 999, 998]
    probs_big = softmax(z_big)
    print(f"  Raw: {z_big}  (ค่าใหญ่มาก!)")
    print(f"  Softmax: {[round(p, 4) for p in probs_big]}")
    print("  ✅ ไม่ overflow เพราะลบ max ก่อน!")

    # --- Test 3: ค่าเท่ากัน → Uniform ---
    print("\n--- Test 3: ค่าเท่ากัน ---")
    z_equal = [1.0, 1.0, 1.0]
    probs_equal = softmax(z_equal)
    print(f"  Raw: {z_equal}")
    print(f"  Softmax: {[round(p, 4) for p in probs_equal]}")
    assert all(abs(p - 1/3) < 0.001 for p in probs_equal), "Should be uniform!"
    print("  ✅ Uniform distribution (1/3 each)")

    # --- Test 4: Cross-Entropy Loss ---
    print("\n--- Test 4: Cross-Entropy Loss ---")
    y_true = [1, 0, 0]  # คำตอบจริง = แมว

    cases = [
        ([0.9, 0.05, 0.05], "แม่นมาก"),
        ([0.5, 0.3, 0.2],   "กลางๆ"),
        ([0.1, 0.7, 0.2],   "ผิด!"),
    ]
    for y_pred, desc in cases:
        loss = cross_entropy(y_true, y_pred)
        print(f"  ŷ={y_pred} ({desc:>7}) → Loss = {loss:.4f}")

    print(f"\n  ยิ่งแม่น → Loss ยิ่งต่ำ ✅")

    # --- Test 5: Full Pipeline ---
    print("\n--- Test 5: Full Pipeline (Raw → Softmax → Loss) ---")
    y_true = [1, 0, 0]  # แมว

    raw_outputs = [
        [5.0, 2.0, 0.1],   # มั่นใจแมว
        [2.0, 2.0, 2.0],   # ไม่รู้เลย
        [0.1, 4.0, 1.0],   # คิดว่าหมา (ผิด!)
    ]

    for raw in raw_outputs:
        probs = softmax(raw)
        loss = cross_entropy(y_true, probs)
        print(f"\n  Raw: {raw}")
        print_probs(labels, probs)
        print(f"    Loss: {loss:.4f}")

    # --- Test 6: Verify −ln(ŷ_correct) shortcut ---
    print("\n--- Test 6: Verify shortcut ---")
    z = [2.0, 1.0, 0.1]
    probs = softmax(z)
    y = [0, 1, 0]  # คำตอบจริง = หมา
    full = cross_entropy(y, probs)
    shortcut = -math.log(probs[1])  # ดูแค่ช่องหมา
    print(f"  Full formula:       {full:.6f}")
    print(f"  −ln(ŷ_หมา):        {shortcut:.6f}")
    assert abs(full - shortcut) < 1e-10, "Should be equal!"
    print(f"  ✅ เท่ากัน! ดูแค่ช่องคำตอบจริงก็พอ")

    print("\n" + "=" * 60)
    print("  All tests passed! 🎉")
    print("=" * 60)
