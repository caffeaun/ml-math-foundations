/*
╔══════════════════════════════════════════════════════════════╗
║  Exercise 2: Gradient Descent from Scratch (Rust)           ║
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

2D Function:
  f(x, y) = x² + 2y²
  ∂f/∂x = 2x   (มอง y เป็นค่าคงที่ → 2y² หายไป)
  ∂f/∂y = 4y   (มอง x เป็นค่าคงที่ → x² หายไป)
  ∇f = (2x, 4y)
  จุดต่ำสุด: (0, 0), f = 0

🎯 EXERCISES
============
1. 1D Gradient Descent: หา x ที่ f(x) = x²−4x+4 ต่ำสุด
2. เปรียบเทียบ learning rate: เล็กเกิน, พอดี, ใหญ่เกิน
3. 2D Gradient Descent: f(x,y) = x² + 2y² (ใช้ Partial Derivative)

🏃 HOW TO RUN
==============
cargo run --bin ex2_gradient_descent

🦀 RUST CONCEPTS ที่จะได้เรียน
===============================
1. let mut x: f64  — ประกาศตัวแปรที่เปลี่ยนค่าได้พร้อมระบุ type
2. for i in 0..n   — range loop (เหมือน for i in range(n) ใน Python)
3. &[f64]          — slice reference (เหมือน &Vec แต่ทั่วไปกว่า)
4. format strings  — {:>10.4} = จัดขวา ความกว้าง 10 ทศนิยม 4
5. .abs()          — absolute value (เหมือน abs() ใน Python)
*/

fn main() {
    println!("{}", "=".repeat(60));
    println!("  Exercise 2: Gradient Descent (Rust)");
    println!("  f(x) = x² − 4x + 4,  f'(x) = 2x − 4");
    println!("  จุดต่ำสุดจริง: x = 2, f(2) = 0");
    println!("{}", "=".repeat(60));

    // ================================================================
    // Test 1: 1D Gradient Descent
    // ================================================================
    //
    // ทำซ้ำทุกรอบ:
    //   ขั้น 1: หา gradient f'(x) ณ ตำแหน่งปัจจุบัน
    //   ขั้น 2: ขยับ x ไปตรงข้าม gradient → x_new = x − lr × f'(x)
    //
    // เทียบกับ Python:
    //   Python: x = x_start           — เปลี่ยนค่าได้เลย
    //   Rust:   let mut x = 10.0_f64  — ต้องบอก mut!
    println!("\n--- Test 1: 1D  f(x) = x² − 4x + 4 ---");
    println!("  Target: x = 2, f(2) = 0\n");

    let mut x: f64 = 10.0;     // จุดเริ่มต้น (ไกลจากจุดต่ำสุด)
    let lr: f64 = 0.1;         // learning rate (ขนาดก้าว)
    let epochs = 50;            // จำนวนรอบ

    println!("  {:>5}  {:>10}  {:>10}  {:>10}", "Epoch", "x", "f(x)", "f'(x)");
    println!("  {}", "-".repeat(42));

    for i in 0..epochs {
        // ขั้น 1: คำนวณค่าฟังก์ชันและ derivative ณ จุดปัจจุบัน
        //
        // f(x)  = x² − 4x + 4   → ค่าฟังก์ชัน (ความสูงบนเขา)
        // f'(x) = 2x − 4         → ความชัน (derivative จาก Power Rule)
        //   x²  → 2x    (Power Rule: เลขยกกำลังลงมาข้างหน้า กำลังลด 1)
        //   -4x → -4    (Power Rule: x¹ → 1)
        //   4   → 0     (ค่าคงที่ → 0)
        let fx = x * x - 4.0 * x + 4.0;    // f(x)  = x² − 4x + 4
        let grad = 2.0 * x - 4.0;           // f'(x) = 2x − 4

        // แสดงผล 8 แถวแรก + แถวสุดท้าย
        if i < 8 || i == epochs - 1 {
            println!("  {:>5}  {:>10.4}  {:>10.4}  {:>10.4}", i, x, fx, grad);
        } else if i == 8 {
            println!("  {:>5}", "...");
        }

        // ขั้น 2: Gradient Descent step
        //   x_new = x_old − lr × f'(x)
        //   เดินไป "ตรงข้าม" ความชัน (−gradient = ลงเขา)
        x = x - lr * grad;
    }

    println!("\n  Final: x = {:.6} (target: 2.0)", x);
    assert!((x - 2.0).abs() < 0.01, "Should converge to ~2.0");
    println!("  ✅ Converged!");

    // ================================================================
    // Test 2: Learning Rate Comparison
    // ================================================================
    //
    // เปรียบเทียบผลกระทบของ lr ต่างๆ:
    //   lr เล็ก (0.01)  → ช้ามาก ยังไม่ถึงจุดต่ำสุด
    //   lr พอดี (0.1-0.5) → ลู่เข้าดี
    //   lr ใหญ่ (0.9)   → ยังลู่เข้าแต่กระเด้งเยอะ
    //
    // เทียบกับ Python:
    //   Python: for lr in [0.01, 0.1, 0.5, 0.9]:
    //   Rust:   for &lr in &[0.01, 0.1, 0.5, 0.9] {
    //
    //   &[...] = slice (reference ไปยัง array)
    //   for &lr = destructure: ดึงค่า f64 ออกจาก reference
    println!("\n--- Test 2: Learning Rate Comparison ---");
    println!("  เปรียบเทียบ lr ต่างๆ (50 epochs)\n");
    for &lr in &[0.01, 0.1, 0.5, 0.9] {
        let mut x = 10.0_f64;
        for _ in 0..50 {                    // _ = ไม่สนค่า index
            let grad = 2.0 * x - 4.0;
            x = x - lr * grad;
        }
        let fx = x * x - 4.0 * x + 4.0;
        let status = if (x - 2.0).abs() < 0.1 { "✅" } else { "⚠️" };
        println!("  lr={:<5}  →  x={:>8.4}, f(x)={:>10.6}  {}", lr, x, fx, status);
    }

    // ================================================================
    // Test 3: 2D Gradient Descent (ใช้ Partial Derivative)
    // ================================================================
    //
    // f(x, y) = x² + 2y²
    //   ∂f/∂x = 2x   (มอง y เป็นค่าคงที่ → 2y² หายเป็น 0)
    //   ∂f/∂y = 4y   (มอง x เป็นค่าคงที่ → x² หายเป็น 0)
    //   ∇f = (∂f/∂x, ∂f/∂y) = (2x, 4y)
    //
    // เหมือน 1D แต่ทำทีละตัวแปร:
    //   x_new = x − lr × ∂f/∂x
    //   y_new = y − lr × ∂f/∂y
    //
    // จุดต่ำสุด: (0, 0), f = 0
    println!("\n--- Test 3: 2D  f(x,y) = x² + 2y² ---");
    println!("  Target: (0, 0), f = 0\n");

    let mut x: f64 = 8.0;      // จุดเริ่มต้น x (ไกลจาก 0)
    let mut y: f64 = 5.0;      // จุดเริ่มต้น y (ไกลจาก 0)
    let lr = 0.1;

    println!("  {:>5}  {:>8}  {:>8}  {:>10}", "Epoch", "x", "y", "f(x,y)");
    println!("  {}", "-".repeat(35));

    for i in 0..30 {
        let fxy = x * x + 2.0 * y * y;     // f(x, y) = x² + 2y²

        if i < 6 || i >= 28 {
            println!("  {:>5}  {:>8.4}  {:>8.4}  {:>10.4}", i, x, y, fxy);
        } else if i == 6 {
            println!("  {:>5}", "...");
        }

        // Gradient: ∇f = (∂f/∂x, ∂f/∂y) = (2x, 4y)
        let gx = 2.0 * x;    // ∂f/∂x = 2x  (y ไม่มีผล)
        let gy = 4.0 * y;    // ∂f/∂y = 4y  (x ไม่มีผล)

        // Gradient Descent: ขยับทั้ง x และ y
        x = x - lr * gx;
        y = y - lr * gy;
    }

    let final_f = x * x + 2.0 * y * y;
    println!("\n  Final: ({:.4}, {:.4}), f = {:.6}", x, y, final_f);
    assert!(x.abs() < 0.5 && y.abs() < 0.5);
    println!("  ✅ Converged near (0, 0)!");

    println!("\n{}", "=".repeat(60));
    println!("  All tests passed! 🎉");
    println!("{}", "=".repeat(60));
}
