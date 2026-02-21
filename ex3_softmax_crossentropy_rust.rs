/*
╔══════════════════════════════════════════════════════════════╗
║  Exercise 3: Softmax + Cross-Entropy from Scratch (Rust)    ║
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
4. ทดสอบ: overflow protection, uniform distribution, shortcut formula

🏃 HOW TO RUN
==============
cargo run --bin ex3_softmax_crossentropy

🦀 RUST CONCEPTS ที่จะได้เรียน
===============================
1. use std::f64::consts::E  — import ค่าคงที่ e (2.71828...)
2. f64::NEG_INFINITY        — ค่า -∞ (ใช้เป็นค่าเริ่มต้นหา max)
3. .fold()                  — reduce/accumulate (เหมือน functools.reduce)
4. .cloned()                — copy ค่าออกจาก reference
5. .ln()                    — natural log (เหมือน math.log ใน Python)
6. .iter().sum()            — ผลรวม (เหมือน sum() ใน Python)
*/

use std::f64::consts::E;   // e = 2.71828... (ฐานของ natural log)

// ================================================================
// Part 1: Softmax
// ================================================================

/// แปลง raw scores → probability distribution
///
/// ขั้นตอน (เหมือน Python เป๊ะ):
///   1. หา max(z) เพื่อกัน overflow (e ยกกำลังเลขใหญ่ = infinity)
///   2. คำนวณ eᶻⁱ⁻ᵐᵃˣ สำหรับทุก i
///   3. หาผลรวม Σ(eᶻ)
///   4. หารแต่ละตัวด้วยผลรวม → ได้ probability
///
/// Trick สำคัญ:
///   Softmax(z) = Softmax(z − max(z))  ← ผลเหมือนกันทุกประการ!
///   แต่ลบ max ก่อนจะทำให้ค่า e^x ไม่ระเบิด
///
/// เทียบกับ Python:
///   Python: max_z = max(z)
///   Rust:   z.iter().cloned().fold(f64::NEG_INFINITY, f64::max)
///
///   .iter()              = สร้าง iterator (ยืมค่าทีละตัว)
///   .cloned()            = copy ค่าจาก &f64 → f64
///   .fold(init, fn)      = เริ่มจาก init แล้วทำ fn กับทุกตัว
///   f64::NEG_INFINITY    = -∞ (ค่าเริ่มต้น เพื่อให้ตัวแรกชนะเสมอ)
///   f64::max             = เอาตัวที่ใหญ่กว่า
fn softmax(z: &Vec<f64>) -> Vec<f64> {
    // ขั้น 1: หา max เพื่อกัน overflow
    //   Python: max_z = max(z)
    //   Rust ไม่มี max() สำหรับ f64 โดยตรง เพราะ NaN ทำให้เปรียบเทียบไม่ได้
    //   ต้องใช้ fold แทน
    let max_z = z.iter().cloned().fold(f64::NEG_INFINITY, f64::max);

    // ขั้น 2: e^(z - max) สำหรับทุกตัว
    //   Python: exp_z = [math.exp(zi - max_z) for zi in z]
    //   Rust:   z.iter().map(|zi| E.powf(zi - max_z)).collect()
    //
    //   E.powf(x) = e^x (E คือค่า e ที่ import มาจาก std)
    let exp_z: Vec<f64> = z.iter().map(|zi| E.powf(zi - max_z)).collect();

    // ขั้น 3: หาผลรวม
    //   Python: sum_exp = sum(exp_z)
    //   Rust:   exp_z.iter().sum()
    let sum_exp: f64 = exp_z.iter().sum();

    // ขั้น 4: หารแต่ละตัวด้วยผลรวม → probability
    //   Python: [e / sum_exp for e in exp_z]
    //   Rust:   exp_z.iter().map(|e| e / sum_exp).collect()
    exp_z.iter().map(|e| e / sum_exp).collect()
}


// ================================================================
// Part 2: Cross-Entropy Loss
// ================================================================

/// วัดว่า AI ทำนายผิดแค่ไหน
///
/// Loss = −Σ yᵢ × ln(ŷᵢ + eps)
///
/// ขั้นตอน:
///   1. คูณ yᵢ × ln(ŷᵢ) ทุกช่อง
///   2. บวกรวม แล้วติดลบ
///
/// เนื่องจาก y_true เป็น one-hot (มีแค่ 1 ช่อง = 1):
///   เทอมที่ y=0 → 0 × ln(ŷ) = 0 (หายไป)
///   เทอมที่ y=1 → 1 × ln(ŷ) = ln(ŷ)
///   ดังนั้น Loss = −ln(ŷ ของช่องคำตอบจริง)
///
/// eps = 1e-15 เพื่อกัน ln(0) = -infinity
///
/// เทียบกับ Python:
///   Python: for y, yp in zip(y_true, y_pred):
///   Rust:   for (y, yp) in y_true.iter().zip(y_pred.iter())
///
///   .zip() = จับคู่สมาชิกทีละตัว (เหมือน zip() ใน Python)
///   .ln()  = natural log (เหมือน math.log() ใน Python)
fn cross_entropy(y_true: &Vec<f64>, y_pred: &Vec<f64>) -> f64 {
    let eps = 1e-15;   // กัน ln(0) = -infinity
    let mut loss = 0.0;
    for (y, yp) in y_true.iter().zip(y_pred.iter()) {
        loss += -y * (yp + eps).ln();
    }
    loss
}


// ================================================================
// Tests
// ================================================================

fn main() {
    println!("{}", "=".repeat(60));
    println!("  Exercise 3: Softmax + Cross-Entropy (Rust)");
    println!("{}", "=".repeat(60));

    // --- Test 1: Softmax พื้นฐาน ---
    println!("\n--- Test 1: Softmax ---");
    let z = vec![2.0, 1.0, 0.1];
    let probs = softmax(&z);
    println!("  Raw:     {:?}", z);
    println!("  Softmax: [{:.4}, {:.4}, {:.4}]", probs[0], probs[1], probs[2]);
    let sum: f64 = probs.iter().sum();
    println!("  Sum:     {:.6}", sum);
    // Softmax ต้องรวมเป็น 1 เสมอ
    assert!((sum - 1.0).abs() < 1e-10);
    println!("  ✅ Sum = 1!");

    // --- Test 2: Overflow protection ---
    // ถ้าไม่ลบ max ก่อน: e^1000 = infinity → NaN!
    // ลบ max: e^(1000-1000)=e^0=1 → ปลอดภัย
    println!("\n--- Test 2: Overflow protection ---");
    let z_big = vec![1000.0, 999.0, 998.0];
    let probs_big = softmax(&z_big);
    println!("  Raw: {:?}  (ค่าใหญ่มาก!)", z_big);
    println!("  Softmax: [{:.4}, {:.4}, {:.4}]", probs_big[0], probs_big[1], probs_big[2]);
    println!("  ✅ No overflow! (เพราะลบ max ก่อน)");

    // --- Test 3: ค่าเท่ากัน → Uniform Distribution ---
    // ถ้า input เท่ากันหมด → ทุกตัวต้องได้ 1/n
    println!("\n--- Test 3: Equal inputs → Uniform ---");
    let z_eq = vec![1.0, 1.0, 1.0];
    let probs_eq = softmax(&z_eq);
    println!("  Softmax: [{:.4}, {:.4}, {:.4}]", probs_eq[0], probs_eq[1], probs_eq[2]);
    assert!((probs_eq[0] - 1.0 / 3.0).abs() < 0.001);
    println!("  ✅ Uniform (1/3 each)!");

    // --- Test 4: Cross-Entropy Loss ---
    // คำตอบจริง = แมว (ช่องแรก = 1)
    // ยิ่ง AI มั่นใจในคำตอบถูก → Loss ยิ่งต่ำ (ดี!)
    // ยิ่ง AI มั่นใจในคำตอบผิด → Loss ยิ่งสูง (แย่!)
    println!("\n--- Test 4: Cross-Entropy Loss ---");
    let y_true = vec![1.0, 0.0, 0.0]; // คำตอบจริง = แมว

    let cases: Vec<(Vec<f64>, &str)> = vec![
        (vec![0.9, 0.05, 0.05], "accurate"),   // มั่นใจแมว → Loss ต่ำ
        (vec![0.5, 0.3, 0.2], "mediocre"),      // กลางๆ → Loss กลาง
        (vec![0.1, 0.7, 0.2], "wrong"),          // คิดว่าหมา → Loss สูง
    ];

    for (y_pred, desc) in &cases {
        let loss = cross_entropy(&y_true, y_pred);
        println!("  ŷ={:?} ({:>8}) → Loss = {:.4}", y_pred, desc, loss);
    }
    println!("  ✅ Higher confidence in correct answer → Lower loss!");

    // --- Test 5: Full Pipeline (Raw → Softmax → Loss) ---
    // เหมือนที่เกิดจริงใน Neural Network:
    //   1. Network output ตัวเลขดิบ (raw scores)
    //   2. Softmax แปลงเป็น probability
    //   3. Cross-Entropy วัดว่าผิดแค่ไหน
    println!("\n--- Test 5: Full Pipeline ---");
    let raw = vec![2.0, 1.0, 0.1];
    let probs = softmax(&raw);
    let y = vec![0.0, 1.0, 0.0]; // คำตอบจริง = หมา (ช่องที่ 2)

    // วิธีเต็ม: −Σ yᵢ × ln(ŷᵢ)
    let loss_full = cross_entropy(&y, &probs);

    // วิธีลัด: ดูแค่ช่องคำตอบจริง −ln(ŷ_หมา)
    let loss_shortcut = -(probs[1]).ln();

    println!("  Full formula: {:.6}", loss_full);
    println!("  Shortcut:     {:.6}", loss_shortcut);
    assert!((loss_full - loss_shortcut).abs() < 1e-10);
    println!("  ✅ เท่ากัน! ดูแค่ช่องคำตอบจริงก็พอ");

    println!("\n{}", "=".repeat(60));
    println!("  All tests passed! 🎉");
    println!("{}", "=".repeat(60));
}
